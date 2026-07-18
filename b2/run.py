#!/usr/bin/env python3
"""
b2/run.py — B2 全GPU流水重叠基线

使用 CUDA stream 实现 VLM prefill 和 Expert 去噪的流水线重叠：
  控制周期 N:
    1. 异步 VLM prefill → KV_new (stream A)
    2. 同时用 KV_old 跑去噪 step 0 ~ (switch_step-1) (stream 0)
    3. 等 prefill 完, 切到 KV_new 跑去噪 step switch_step ~ 9
    4. KV_new 成为下一轮的 KV_old

  第一轮 (无旧KV): 串行执行，不重叠。

参数:
  --switch-step  第几步开始用新KV特征 (默认 5, 范围 0-10)
                 0 = 全程等新特征 (无重叠)
                 10 = 全程用旧特征 (不切换)

评测命令 (在项目根目录执行):
  conda activate lerobot
  export MUJOCO_GL=egl HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
  CUDA_VISIBLE_DEVICES=0 python -m b2.run --suite libero_spatial --n_episodes 10
  CUDA_VISIBLE_DEVICES=0 python -m b2.run --suite libero_spatial --switch-step 3
  CUDA_VISIBLE_DEVICES=0 python -m b2.run --switch-step 0
"""

import argparse
import functools
import json
import os
import sys
import time

import torch

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in [_project_root, os.path.join(_project_root, "..", "lerobot", "src")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluator as E


_prof_ctx = E.ProfilingContext()


def apply_b2_patch(switch_step: int):
    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching

    """
    B2 patch: 全 GPU 流水重叠
    - 用两个 CUDA stream 实现 prefill 和 deno 重叠
    - switch_step 控制第几步切换新特征
    """
    # 全局流水线状态: 上一轮的 KV, 第一轮没有
    pipeline_state = {"old_kv": None, "old_prefix_pad": None}

    orig_sample = VLAFlowMatching.sample_actions

    @functools.wraps(orig_sample)
    def patched_sample(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        is_first = (pipeline_state["old_kv"] is None)
        is_warmup = _prof_ctx.total.calls < E.WARMUP_STEPS

        num_steps = self.config.num_steps  # 10
        dt = -1.0 / num_steps
        bsize, device = state.shape[0], state.device

        # ── embed_prefix (先做, 两个分支都要) ──
        with E.CudaTimer(_prof_ctx.total):
            with E.CudaTimer(_prof_ctx.prefix_embed):
                prefix_embs, prefix_pad, prefix_att = self.embed_prefix(
                    images, img_masks, lang_tokens, lang_masks, state=state
                )
                P = prefix_pad.shape[1]
                if is_first:
                    print(f"\n  [B2] first cycle: prefix_len={P}, switch_step={switch_step}")

            # ── 创建 stream ──
            pref_stream = torch.cuda.Stream()  # stream A: prefill

            with torch.cuda.stream(pref_stream):
                # 异步 VLM prefill → KV_new
                with E.CudaTimer(_prof_ctx.vlm_prefill):
                    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
                    att_2d = make_att_2d_masks(prefix_pad, prefix_att)
                    pos = torch.cumsum(prefix_pad, dim=1) - 1
                    _, kv_new = self.vlm_with_expert.forward(
                        attention_mask=att_2d, position_ids=pos,
                        past_key_values=None, inputs_embeds=[prefix_embs, None],
                        use_cache=self.config.use_cache, fill_kv_cache=True,
                    )
            # KV 验证 (第一次记录)
            if _prof_ctx.kv_report is None:
                _prof_ctx.kv_report = E.validate_kv_cache(kv_new, P)

            # ── 决定用哪个 KV 去噪 ──
            if is_first or switch_step == 0:
                # 第一轮 或 switch_step=0: 等 prefill 完, 全程用新KV
                torch.cuda.synchronize()
                main_kv = kv_new
                main_pad = prefix_pad
            elif switch_step >= num_steps:
                # switch_step=10: 全程用旧KV, prefill 白做了
                main_kv = pipeline_state["old_kv"]
                main_pad = pipeline_state["old_prefix_pad"]
            else:
                # switch_step 在 1~9 之间: 先旧后新
                main_kv = pipeline_state["old_kv"]
                main_pad = pipeline_state["old_prefix_pad"]

            # ── 初始化噪声 ──
            if noise is None:
                noise = self.sample_noise((bsize, self.config.chunk_size, self.config.max_action_dim), device)
            x_t = noise

            with E.CudaTimer(_prof_ctx.denoise_total):
                for step in range(num_steps):
                    time_tensor = torch.tensor(1.0 + step * dt, dtype=torch.float32, device=device).expand(bsize)

                    # 到达切换步且未切换 → 等 prefill 完成, 切换 KV
                    if not is_first and step == switch_step and 0 < switch_step < num_steps:
                        torch.cuda.synchronize()
                        main_kv = kv_new
                        main_pad = prefix_pad
                        if is_first:
                            print(f"  [B2] step {step}: switched to new KV")

                    with E.CudaTimer(_prof_ctx.denoise_steps[step]):
                        v_t = self._b2_denoise(main_pad, main_kv, x_t, time_tensor, device)
                    x_t = x_t + dt * v_t

        # 记录采样时间
        this_call_ms = _prof_ctx.total.total_ms - _prof_ctx._prev_cumulative_ms
        _prof_ctx._prev_cumulative_ms = _prof_ctx.total.total_ms
        if not is_warmup:
            _prof_ctx.total_samples.append(this_call_ms)
        else:
            _prof_ctx.warmup_count += 1

        # 保存本轮 KV 供下一轮用
        pipeline_state["old_kv"] = kv_new
        pipeline_state["old_prefix_pad"] = prefix_pad

        ac = x_t.detach().cpu()
        if _prof_ctx.first_action_chunk is None:
            _prof_ctx.first_action_chunk = ac
            print(f"  [B2] Action Chunk: {list(ac.shape)}, range [{ac.min().item():.4f}, {ac.max().item():.4f}]")
        return x_t

    # ── denoise_step patch ──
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
    VLAFlowMatching._b2_denoise = patched_denoise


# =====================================================================
# CLI
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="B2: 全GPU 流水重叠基线")
    parser.add_argument("--suite", nargs="+", default=["libero_spatial"], metavar="SUITE")
    parser.add_argument("--n_episodes", type=int, default=10)
    parser.add_argument("--empty_cameras", type=int, default=0)
    parser.add_argument("--n_action_steps", type=int, default=10)
    parser.add_argument("--switch-step", type=int, default=5, choices=range(0, 11),
                        help="第几步开始用新 KV 特征 (默认 5, 范围 0-10)")
    parser.add_argument("--output_dir", default="./output/b2")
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
    print(f"  B2 — 采集 Operator Inventory (switch_step={args.switch_step})")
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
    apply_b2_patch(args.switch_step)
    _prof_ctx.variant_name = f"B2(switch={args.switch_step})"

    # 评测
    suite_list = []
    for s in args.suite:
        suite_list.extend([x.strip() for x in s.split(",")])

    suite_results = E.run_libero(suite_list, args.n_episodes, "cuda",
                                  args.empty_cameras, args.n_action_steps, output_dir)
    E.print_success_summary(suite_list, suite_results)

    # profiling report
    if _prof_ctx.total.calls > 0:
        print()
        print(_prof_ctx.print_report())

        results = {
            "config": {"variant": "B2", "switch_step": args.switch_step,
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

        json_path = os.path.join(output_dir, f"b2_switch{args.switch_step}_results.json")
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  结果已保存到: {json_path}")


if __name__ == "__main__":
    main()
