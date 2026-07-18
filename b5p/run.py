#!/usr/bin/env python3
"""
b5p/run.py — B5′ GPU低比特Expert基线

在 B2 流水线重叠的基础上, 对 Expert 线性层进行低比特量化:
  - VLM:   保持 FP16 (不量化)
  - Expert: 量化到 W4/W3/W2 (lm_expert + action projections)

参数:
  --w-bit       量化位宽, 2/3/4 (默认 4)
  --switch-step 第几步切换新 KV (默认 5)

评测命令:
  conda activate lerobot
  export MUJOCO_GL=egl HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
  CUDA_VISIBLE_DEVICES=0 python b5p/run.py --suite libero_spatial --w-bit 4
  CUDA_VISIBLE_DEVICES=0 python b5p/run.py --suite libero_spatial --w-bit 3
  CUDA_VISIBLE_DEVICES=0 python b5p/run.py --suite libero_spatial --w-bit 2
"""

import argparse
import functools
import json
import os
import sys
import copy

import torch
import torch.nn as nn

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in [_project_root, os.path.join(_project_root, "..", "lerobot", "src")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluator as E


_prof_ctx = E.ProfilingContext()


# =====================================================================
# 权重量化工具
# =====================================================================
def fake_quantize_weight(w: torch.Tensor, w_bit: int) -> torch.Tensor:
    """对权重做 fake quantization: 按 min-max 缩放到 int, 再反量化回 float.

    Args:
        w: 权重张量 (任意 shape)
        w_bit: 量化位宽 (2, 3, 4)

    Returns:
        量化后的浮点权重复制 (detach, 不修改原图)
    """
    if w_bit >= 16:
        return w.clone()

    # per-channel 对称量化: 对每个 out_channel 独立缩放
    # 权重 shape: [out_dim, in_dim]
    orig_shape = w.shape
    w_2d = w.view(orig_shape[0], -1)  # [out_dim, rest]

    q_max = 2 ** (w_bit - 1) - 1
    q_min = -(2 ** (w_bit - 1))

    w_absmax = w_2d.abs().max(dim=1, keepdim=True).values  # [out_dim, 1]
    w_absmax = w_absmax.clamp(min=1e-8)
    scale = w_absmax / q_max  # [out_dim, 1]

    w_quant = torch.round(w_2d / scale).clamp(q_min, q_max)
    w_dequant = w_quant * scale
    return w_dequant.view(orig_shape)


def fake_quantize_linear(layer: nn.Linear, w_bit: int):
    """对 Linear 层的权重做 in-place fake quantization."""
    with torch.no_grad():
        layer.weight.copy_(fake_quantize_weight(layer.weight, w_bit))


def quantize_expert_weights(model, w_bit: int):
    """对模型中 Expert 部分的所有线性层做量化。

    量化范围:
      - Expert transformer: lm_expert 的 16 层 (q/k/v/o + gate/down/up)
      - Projection 层: action_in_proj, action_out_proj, action_time_mlp_in/out
    不量化:
      - VLM 部分 (vlm, vision encoder, state_proj)
    """
    if w_bit >= 16:
        print(f"  [B5′] w_bit={w_bit} ≥ 16, 跳过量化")
        return

    expert = model.vlm_with_expert.lm_expert
    quantized_layers = []

    # Expert transformer 各层
    for i, layer in enumerate(expert.layers):
        for pn in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            fake_quantize_linear(getattr(layer.self_attn, pn), w_bit)
            quantized_layers.append(f"expert.layer_{i}.self_attn.{pn}")
        for pn in ["gate_proj", "down_proj", "up_proj"]:
            fake_quantize_linear(getattr(layer.mlp, pn), w_bit)
            quantized_layers.append(f"expert.layer_{i}.mlp.{pn}")

    # Expert 侧 projection 层
    for name, module in [("action_in_proj", model.action_in_proj),
                         ("action_out_proj", model.action_out_proj),
                         ("action_time_mlp_in", model.action_time_mlp_in),
                         ("action_time_mlp_out", model.action_time_mlp_out)]:
        fake_quantize_linear(module, w_bit)
        quantized_layers.append(f"projection.{name}")

    # 保持 VLM 不动 (state_proj 归 VLM 侧, 不量化)
    print(f"  [B5′] 已量化 {len(quantized_layers)} 个线性层到 W{w_bit}")


# =====================================================================
# B5′ patch: B2 + Expert 低比特
# =====================================================================
def apply_b5p_patch(switch_step: int, w_bit: int):
    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching

    pipeline_state = {"old_kv": None, "old_prefix_pad": None}

    orig_sample = VLAFlowMatching.sample_actions

    @functools.wraps(orig_sample)
    def patched_sample(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        # 每个模型实例首次调用时量化 Expert 权重
        if w_bit < 16 and not getattr(self, '_b5p_quantized', False):
            quantize_expert_weights(self, w_bit)
            self._b5p_quantized = True

        is_first = (pipeline_state["old_kv"] is None)
        is_warmup = _prof_ctx.total.calls < E.WARMUP_STEPS
        num_steps = self.config.num_steps
        dt = -1.0 / num_steps
        bsize, device = state.shape[0], state.device

        with E.CudaTimer(_prof_ctx.total):
            with E.CudaTimer(_prof_ctx.prefix_embed):
                prefix_embs, prefix_pad, prefix_att = self.embed_prefix(
                    images, img_masks, lang_tokens, lang_masks, state=state
                )
                P = prefix_pad.shape[1]
                if is_first:
                    print(f"\n  [B5′] first cycle: prefix_len={P}, switch_step={switch_step}, w_bit={w_bit}")

            pref_stream = torch.cuda.Stream()
            with torch.cuda.stream(pref_stream):
                with E.CudaTimer(_prof_ctx.vlm_prefill):
                    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
                    att_2d = make_att_2d_masks(prefix_pad, prefix_att)
                    pos = torch.cumsum(prefix_pad, dim=1) - 1
                    _, kv_new = self.vlm_with_expert.forward(
                        attention_mask=att_2d, position_ids=pos,
                        past_key_values=None, inputs_embeds=[prefix_embs, None],
                        use_cache=self.config.use_cache, fill_kv_cache=True,
                    )
            if _prof_ctx.kv_report is None:
                _prof_ctx.kv_report = E.validate_kv_cache(kv_new, P)

            if is_first or switch_step == 0:
                torch.cuda.synchronize()
                main_kv = kv_new
                main_pad = prefix_pad
            elif switch_step >= num_steps:
                main_kv = pipeline_state["old_kv"]
                main_pad = pipeline_state["old_prefix_pad"]
            else:
                main_kv = pipeline_state["old_kv"]
                main_pad = pipeline_state["old_prefix_pad"]

            if noise is None:
                noise = self.sample_noise((bsize, self.config.chunk_size, self.config.max_action_dim), device)
            x_t = noise

            with E.CudaTimer(_prof_ctx.denoise_total):
                for step in range(num_steps):
                    time_tensor = torch.tensor(1.0 + step * dt, dtype=torch.float32, device=device).expand(bsize)
                    if not is_first and step == switch_step and 0 < switch_step < num_steps:
                        torch.cuda.synchronize()
                        main_kv = kv_new
                        main_pad = prefix_pad
                    with E.CudaTimer(_prof_ctx.denoise_steps[step]):
                        # 使用低比特 Expert (denoise_step 内调用 quantized 权重)
                        v_t = self._b5p_denoise(main_pad, main_kv, x_t, time_tensor, device)
                    x_t = x_t + dt * v_t

        this_call_ms = _prof_ctx.total.total_ms - _prof_ctx._prev_cumulative_ms
        _prof_ctx._prev_cumulative_ms = _prof_ctx.total.total_ms
        if not is_warmup:
            _prof_ctx.total_samples.append(this_call_ms)
        else:
            _prof_ctx.warmup_count += 1

        pipeline_state["old_kv"] = kv_new
        pipeline_state["old_prefix_pad"] = prefix_pad

        ac = x_t.detach().cpu()
        if _prof_ctx.first_action_chunk is None:
            _prof_ctx.first_action_chunk = ac
            print(f"  [B5′] Action Chunk: {list(ac.shape)}, range [{ac.min().item():.4f}, {ac.max().item():.4f}]")
        return x_t

    # denoise_step (与 B2 一致, 但调用的权重已被量化)
    orig_denoise = VLAFlowMatching.denoise_step

    @functools.wraps(orig_denoise)
    def patched_denoise(self, prefix_pad, past_kv, x_t, timestep, device=None):
        dev = device or "cuda"
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

        suffix_embs, suffix_pad, suffix_att = self.embed_suffix(x_t, timestep)
        sl, bs, pl = suffix_pad.shape[1], prefix_pad.shape[0], prefix_pad.shape[1]
        prefix_pad_2d = prefix_pad[:, None, :].expand(bs, sl, pl)
        suffix_att_2d = make_att_2d_masks(suffix_pad, suffix_att)
        full_att = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
        pos = torch.sum(prefix_pad, dim=-1)[:, None] + torch.cumsum(suffix_pad, dim=1) - 1

        outs, _ = self.vlm_with_expert.forward(
            attention_mask=full_att, position_ids=pos,
            past_key_values=past_kv, inputs_embeds=[None, suffix_embs],
            use_cache=self.config.use_cache, fill_kv_cache=False,
        )
        suffix_out = outs[1][:, -self.config.chunk_size:].to(dtype=torch.float32)
        with E.CudaTimer(_prof_ctx.action_out):
            return self.action_out_proj(suffix_out)

    VLAFlowMatching.sample_actions = patched_sample
    VLAFlowMatching._b5p_denoise = patched_denoise


# =====================================================================
# CLI
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="B5′: GPU 低比特 Expert 基线")
    parser.add_argument("--suite", nargs="+", default=["libero_spatial"], metavar="SUITE")
    parser.add_argument("--n_episodes", type=int, default=10)
    parser.add_argument("--empty_cameras", type=int, default=0)
    parser.add_argument("--n_action_steps", type=int, default=10)
    parser.add_argument("--switch-step", type=int, default=5, choices=range(0, 11),
                        help="第几步开始用新 KV (默认 5)")
    parser.add_argument("--w-bit", type=int, default=4, choices=[2, 3, 4],
                        help="Expert 量化位宽 (默认 4)")
    parser.add_argument("--output_dir", default="./output/b5p")
    parser.add_argument("--inventory_only", action="store_true")
    args = parser.parse_args()

    output_dir = os.path.join(E.PROJECT_DIR, args.output_dir) if not os.path.isabs(args.output_dir) else args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    for k, v in [("MUJOCO_GL", "egl"), ("HF_ENDPOINT", "https://hf-mirror.com"), ("HF_HUB_DISABLE_XET", "1")]:
        os.environ.setdefault(k, v)

    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching

    # operator inventory
    print("=" * 72)
    print(f"  B5′ — 采集 Operator Inventory (w_bit={args.w_bit})")
    print("=" * 72)
    cfg = SmolVLAConfig(vlm_model_name="HuggingFaceTB/SmolVLM2-500M-Video-Instruct", load_vlm_weights=True,
                        attention_mode="cross_attn", num_vlm_layers=16, self_attn_every_n_layers=2,
                        expert_width_multiplier=0.75, max_state_dim=32, max_action_dim=32,
                        chunk_size=50, num_steps=10, use_cache=True, add_image_special_tokens=False,
                        prefix_length=-1, resize_imgs_with_padding=(512, 512))
    dm = VLAFlowMatching(cfg)
    inv = E.collect_operator_inventory(dm)
    E.save_operator_inventory(inv, os.path.join(output_dir, "operator_inventory.csv"))
    del dm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if args.inventory_only:
        return

    # patch
    apply_b5p_patch(args.switch_step, args.w_bit)
    _prof_ctx.variant_name = f"B5′(W{args.w_bit}, switch={args.switch_step})"

    suite_list = []
    for s in args.suite:
        suite_list.extend([x.strip() for x in s.split(",")])

    suite_results = E.run_libero(suite_list, args.n_episodes, "cuda",
                                  args.empty_cameras, args.n_action_steps, output_dir)
    E.print_success_summary(suite_list, suite_results)

    if _prof_ctx.total.calls > 0:
        print()
        print(_prof_ctx.print_report())

        results = {
            "config": {"variant": "B5′", "w_bit": args.w_bit, "switch_step": args.switch_step,
                       "suite": suite_list, "n_episodes": args.n_episodes},
            "success_rate": {s: suite_results.get(s, {}) for s in suite_list},
            "contract_v2": {"storage_shape": E.KV_STORAGE_SHAPE, "dtype": "bfloat16",
                            "max_prefix_len": E.MAX_PREFIX_LEN, "num_layers": E.VLM_NUM_LAYERS},
            "profiling": {
                "n_calls": _prof_ctx.total.calls,
                "total_ms_avg": float(torch.tensor(_prof_ctx.total_samples).mean()) if _prof_ctx.total_samples else 0,
                "total_ms_samples": [float(x) for x in _prof_ctx.total_samples],
                "phases": {
                    "embed_prefix": {"total_ms": _prof_ctx.prefix_embed.total_ms, "calls": _prof_ctx.prefix_embed.calls},
                    "vlm_prefill": {"total_ms": _prof_ctx.vlm_prefill.total_ms, "calls": _prof_ctx.vlm_prefill.calls},
                    "denoise_steps_ms": [t.total_ms for t in _prof_ctx.denoise_steps],
                    "denoise_total_ms": _prof_ctx.denoise_total.total_ms,
                    "action_out": {"total_ms": _prof_ctx.action_out.total_ms, "calls": _prof_ctx.action_out.calls},
                },
                "kv_cache": {"matches_spec": _prof_ctx.kv_report["matches"] if _prof_ctx.kv_report else False,
                              "layers": _prof_ctx.kv_report["layers_found"] if _prof_ctx.kv_report else 0,
                              "prefix_len": _prof_ctx.kv_report["prefix_len"] if _prof_ctx.kv_report else 0,
                              "valid_bytes": _prof_ctx.kv_report["valid_bytes"] if _prof_ctx.kv_report else 0},
            },
        }
        if _prof_ctx.first_action_chunk is not None:
            a = _prof_ctx.first_action_chunk.float()
            results["profiling"]["action_chunk"] = {"shape": list(a.shape), "min": float(a.min()),
                                                     "max": float(a.max()), "mean": float(a.mean())}

        json_path = os.path.join(output_dir, f"b5p_w{args.w_bit}_switch{args.switch_step}_results.json")
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  结果已保存到: {json_path}")


if __name__ == "__main__":
    main()
