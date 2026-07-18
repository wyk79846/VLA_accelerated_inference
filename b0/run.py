#!/usr/bin/env python3
"""
b0/run.py — B0 全GPU FP16 串行基线

评测命令 (在项目根目录执行):
  conda activate lerobot
  export MUJOCO_GL=egl HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
  CUDA_VISIBLE_DEVICES=0 python -m b0.run --suite libero_spatial
  CUDA_VISIBLE_DEVICES=0 python -m b0.run --suite libero_spatial libero_object
  CUDA_VISIBLE_DEVICES=0 python -m b0.run --inventory_only
"""

import argparse
import functools
import json
import os
import sys
import time

import torch

# 确保 evaluator.py 和 lerobot 都可导入
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in [_project_root, os.path.join(_project_root, "..", "lerobot", "src")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluator as E


_prof_ctx = E.ProfilingContext()


# =====================================================================
# B0 patch: 全 GPU, 串行, FP16, 无跨设备
# =====================================================================
def apply_b0_patch():
    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching

    orig_sample = VLAFlowMatching.sample_actions

    @functools.wraps(orig_sample)
    def patched_sample(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        is_first = (_prof_ctx.total.calls == 0)
        is_warmup = _prof_ctx.total.calls < E.WARMUP_STEPS

        with E.CudaTimer(_prof_ctx.total):
            # prefix
            with E.CudaTimer(_prof_ctx.prefix_embed):
                prefix_embs, prefix_pad, prefix_att = self.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
                P = prefix_pad.shape[1]
                if is_first:
                    print(f"\n  [B0] prefix_len={P}")

            # VLM prefill
            with E.CudaTimer(_prof_ctx.vlm_prefill):
                from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
                att_2d = make_att_2d_masks(prefix_pad, prefix_att)
                pos = torch.cumsum(prefix_pad, dim=1) - 1
                _, past_kv = self.vlm_with_expert.forward(
                    attention_mask=att_2d, position_ids=pos,
                    past_key_values=None, inputs_embeds=[prefix_embs, None],
                    use_cache=self.config.use_cache, fill_kv_cache=True,
                )
            _prof_ctx.kv_report = E.validate_kv_cache(past_kv, P)

            # 去噪 (全 GPU 串行)
            bsize, device = state.shape[0], state.device
            if noise is None:
                noise = self.sample_noise((bsize, self.config.chunk_size, self.config.max_action_dim), device)
            num_steps, dt = self.config.num_steps, -1.0 / self.config.num_steps
            x_t = noise

            with E.CudaTimer(_prof_ctx.denoise_total):
                for step in range(num_steps):
                    time_tensor = torch.tensor(1.0 + step * dt, dtype=torch.float32, device=device).expand(bsize)
                    with E.CudaTimer(_prof_ctx.denoise_steps[step]):
                        v_t = self._b0_denoise(prefix_pad, past_kv, x_t, time_tensor, device)
                    x_t = x_t + dt * v_t

        this_call_ms = _prof_ctx.total.total_ms - _prof_ctx._prev_cumulative_ms
        _prof_ctx._prev_cumulative_ms = _prof_ctx.total.total_ms
        if not is_warmup:
            _prof_ctx.total_samples.append(this_call_ms)
        else:
            _prof_ctx.warmup_count += 1

        ac = x_t.detach().cpu()
        if is_first:
            _prof_ctx.first_action_chunk = ac
            print(f"  [B0] Action Chunk: {list(ac.shape)}, range [{ac.min().item():.4f}, {ac.max().item():.4f}]")
        return x_t

    # denoise_step patch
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
    VLAFlowMatching._b0_denoise = patched_denoise


# =====================================================================
# CLI
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="B0: 全GPU FP16 串行基线")
    parser.add_argument("--suite", nargs="+", default=["libero_spatial"], metavar="SUITE")
    parser.add_argument("--n_episodes", type=int, default=10)
    parser.add_argument("--empty_cameras", type=int, default=0)
    parser.add_argument("--n_action_steps", type=int, default=10)
    parser.add_argument("--output_dir", default="./output/b0")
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
    print("  B0 — 采集 Operator Inventory")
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
    apply_b0_patch()
    _prof_ctx.variant_name = "B0"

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
            "config": {"variant": "B0", "suite": suite_list, "n_episodes": args.n_episodes},
            "success_rate": {s: suite_results.get(s, {}) for s in suite_list},
            "contract_v2": {"storage_shape": E.KV_STORAGE_SHAPE, "dtype": "bfloat16",
                            "max_prefix_len": E.MAX_PREFIX_LEN, "num_layers": E.VLM_NUM_LAYERS,
                            "num_kv_heads": E.VLM_NUM_KV_HEADS, "head_dim": E.VLM_HEAD_DIM},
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

        json_path = os.path.join(output_dir, "b0_results.json")
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  结果已保存到: {json_path}")


if __name__ == "__main__":
    main()
