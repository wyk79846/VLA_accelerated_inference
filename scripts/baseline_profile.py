#!/usr/bin/env python3
"""
SmolVLA 基线评测 + Profiling (B0)   —— 全 GPU / M2 异构原型

==== 一句话 ====
帮你在 LIBERO 上评测 SmolVLA，同时输出各阶段耗时和 KV cache 结构验证。

==== 评测范围怎么调？====

  (a) 测哪个评测集？
      --suite <名称1> [名称2 ...]     默认 libero_spatial
      --suite libero_spatial libero_object    空格分隔，写几个跑几个

      可用 suite 名:
        libero_spatial   — 10个空间推理任务
        libero_object    — 10个物体操作任务
        libero_goal      — 10个多目标任务
        libero_10        — 10个长序列任务
        libero_90        — 90个任务全集

  (b) 每个任务跑几轮？
      --n_episodes <数字>   默认 10

  (c) 重要！与论文一致的参数：
      --n_action_steps <数字>   每个控制周期执行的动作步数 (默认 10, 论文值)
      --empty_cameras <数字>    补空白相机数 (默认 0, 模型自己处理缺图)

      之前脚本默认 empty_cameras=1 导致 libero_spatial 从 82% 降到 57%.
      现在脚本默认值与论文评价配置一致.

  (c) 挑哪张 GPU？
      CUDA_VISIBLE_DEVICES=0 python baseline_profile.py ...
      CUDA_VISIBLE_DEVICES=1 python baseline_profile.py ...

==== VLM 和 Expert 各跑在哪个设备？====

  --vlm-device    cuda (默认) | cpu    VLM backbone (vision + text transformer)
  --expert-device cuda (默认) | cpu    Action Expert (去噪 decoder)

  全 GPU 基线 (B0):          --vlm-device cuda --expert-device cuda     <-- 默认，不写就行
  全 CPU (调试/对比):        --vlm-device cpu  --expert-device cpu
  M2 异构原型 (GPU→VLM, CPU→Expert):
                             --vlm-device cuda --expert-device cpu

==== 完整示例 ====

  # 激活环境（每次必做）
  source /home/wyk/miniconda3/bin/activate lerobot
  export MUJOCO_GL=egl HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1

  # ── 例1：全 GPU，只跑 libero_spatial（10 tasks × 1 episode）
  CUDA_VISIBLE_DEVICES=0 python baseline_profile.py --suite libero_spatial --n_episodes 1

  # ── 例2：全 GPU，跑 3 个 suite，每个 10 轮 → 最后出一张汇总表
  CUDA_VISIBLE_DEVICES=0 python baseline_profile.py --suite libero_spatial libero_object libero_goal --n_episodes 10

  # ── 例3：M2 原型（VLM 在 GPU，Expert 在 CPU），测 spatial
  CUDA_VISIBLE_DEVICES=0 python baseline_profile.py --vlm-device cuda --expert-device cpu --suite libero_spatial --n_episodes 10

  # ── 例4：只输出算子清单（不需要 GPU 和评测环境）
  CUDA_VISIBLE_DEVICES=0 python baseline_profile.py --inventory_only

==== 输出说明 ====

  1. 成功率 — 每 suite 一行 pc_success，多个 suite 自动算平均
  2. action chunk 验证 — shape/数值范围/NaN/Inf
  3. 阶段耗时 — prefix_embed / vlm_prefill / 10x denoise / action_out
  4. KV cache 验证 — 与 feature_interface.h 契约核对
  5. operator_inventory.csv — 229个线性层的 shape 清单（给搭档做 T-MAC kernel）
  6. baseline_results.json — 全部结构化数据
"""

import argparse
import csv
import functools
import json
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEROBOT_SRC = os.path.join(PROJECT_DIR, "..", "lerobot", "src")
sys.path.insert(0, os.path.abspath(LEROBOT_SRC))


# =====================================================================
# 工具: CUDA event 计时 (GPU) / time.perf_counter (CPU)
# =====================================================================
@dataclass
class TimingSlot:
    label: str
    total_ms: float = 0.0
    calls: int = 0

    def record(self, elapsed_ms: float):
        self.total_ms += elapsed_ms
        self.calls += 1

    @property
    def avg_ms(self):
        return self.total_ms / max(self.calls, 1)


class GPUTimer:
    """CUDA event 计时 — 当 device == cuda 时使用"""

    def __init__(self, slot: TimingSlot):
        self.slot = slot

    def __enter__(self):
        self.start, self.end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        self.start.record()
        return self

    def __exit__(self, *args):
        self.end.record()
        self.end.synchronize()
        self.slot.record(self.start.elapsed_time(self.end))


class CPUTimer:
    """time.perf_counter 计时 — 当 device == cpu 时使用"""

    def __init__(self, slot: TimingSlot):
        self.slot = slot

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.slot.record((time.perf_counter() - self.t0) * 1000)


def make_timer(slot: TimingSlot, device: str):
    return GPUTimer(slot) if device == "cuda" else CPUTimer(slot)


# =====================================================================
# Profiling Context — 跨 episode 累积计时
# =====================================================================
class ProfilingContext:
    def __init__(self):
        self.reset()

    def reset(self):
        self.prefix_embed = TimingSlot("embed_prefix")
        self.vlm_prefill = TimingSlot("vlm_prefill")
        self.kv_transfer = TimingSlot("kv_transfer")
        self.denoise_steps = [TimingSlot(f"denoise_step_{i}") for i in range(10)]
        self.action_out = TimingSlot("action_out_proj")
        self.denoise_total = TimingSlot("denoise_total")
        self.total = TimingSlot("total")
        self.total_samples = []
        self.kv_report = None
        self.first_action_chunk: Optional[torch.Tensor] = None
        self._prev_cumulative_ms = 0.0
        # 用于统计的 device 信息
        self.vlm_dev = "cuda"
        self.expert_dev = "cuda"

    def make_timer(self, slot: TimingSlot):
        return make_timer(slot, self.vlm_dev if "vlm" in slot.label or "embed" in slot.label else self.expert_dev)

    def print_report(self):
        total_ms = self.total.total_ms
        denoise_ms = self.denoise_total.total_ms if self.denoise_total.calls > 0 else sum(t.total_ms for t in self.denoise_steps)
        calls = self.total.calls

        lines = []
        lines.append("=" * 72)
        lines.append(f"  PROFILING REPORT (VLM={self.vlm_dev}, Expert={self.expert_dev})")
        lines.append("=" * 72)
        lines.append(f"  sample_actions 调用次数: {calls}")
        if self.total_samples:
            arr = torch.tensor(self.total_samples)
            lines.append(f"  每次平均总耗时:           {arr.mean().item():.2f} ms")
            if len(arr) > 1:
                lines.append(f"  标准差:                   {arr.std().item():.2f} ms")
                lines.append(f"  最坏:                     {arr.max().item():.2f} ms")
                lines.append(f"  最好:                     {arr.min().item():.2f} ms")
        lines.append("")
        lines.append(f"  {'阶段':<28} {'总耗时(ms)':<12} {'平均/次(ms)':<14} {'次数':<6} {'占比':<8}")
        lines.append(f"  {'-'*28} {'-'*12} {'-'*14} {'-'*6} {'-'*8}")

        rows = [
            ("prefix_embed", self.prefix_embed),
            ("vlm_prefill", self.vlm_prefill),
        ]
        if self.kv_transfer.calls > 0:
            rows.append(("kv_transfer(G→C)", self.kv_transfer))
        for i, t in enumerate(self.denoise_steps):
            rows.append((f"denoise_step_{i}", t))
        rows.append(("action_out_proj", self.action_out))
        rows.append(("denoise_total", self.denoise_total))

        for name, slot in rows:
            p = slot.total_ms / total_ms * 100 if total_ms else 0
            lines.append(f"  {name:<28} {slot.total_ms:<12.1f} {slot.avg_ms:<14.2f} {slot.calls:<6} {p:<8.1f}%")
        lines.append(f"  {'─'*72}")
        lines.append(f"  TOTAL:{self.total.total_ms:.1f} ms ({self.total.calls} calls)")

        # 动作验证
        if self.first_action_chunk is not None:
            a = self.first_action_chunk.float()
            lines.append(f"\n  ── Action Chunk 验证 ──")
            lines.append(f"  shape:  {list(a.shape)}")
            lines.append(f"  dtype:  {self.first_action_chunk.dtype}")
            lines.append(f"  范围:   {a.min().item():.4f} ~ {a.max().item():.4f}")
            lines.append(f"  mean:   {a.mean().item():.6f}")
            lines.append(f"  NaN:    {torch.isnan(a).any().item()}")
            lines.append(f"  Inf:    {torch.isinf(a).any().item()}")
        else:
            lines.append(f"\n  ── Action Chunk: 未捕获 ──")

        # KV 验证
        if self.kv_report:
            v = self.kv_report
            lines.append(f"\n  ── KV Cache 验证 (feature_interface.h) ──")
            if v["matches"]:
                es = v["expected_shape"]
                lines.append(f"  ✓ 契约匹配: {v['layers_found']}层, K/V [{es[0]},{es[1]},{es[2]},{es[3]}], bf16")
                lines.append(f"  KV总大小: {v['kv_bytes']/1024/1024:.2f} MB (prefix_len={v['prefix_len']})")
            else:
                lines.append(f"  ✗ 不匹配: {v['errors']}")
        lines.append("\n" + "=" * 72)
        return "\n".join(lines)


_prof_ctx = ProfilingContext()


# =====================================================================
# KV 验证 (对应 feature_interface.h)
# =====================================================================
def validate_kv_cache(pkv: dict, P: int) -> dict:
    exp = [1, P, 5, 64]
    r = {"layers_found": len(pkv), "expected_layers": 16, "matches": True,
         "expected_shape": exp, "prefix_len": P, "kv_bytes": 0, "errors": []}
    for lid in sorted(pkv.keys()):
        k, v = pkv[lid]["key_states"], pkv[lid]["value_states"]
        r["kv_bytes"] += k.numel() * k.element_size() + v.numel() * v.element_size()
        for nm, t in [("K", k), ("V", v)]:
            if list(t.shape) != exp:
                r["matches"] = False
                r["errors"].append(f"L{lid} {nm}: {list(t.shape)} != {exp}")
        if k.dtype != torch.bfloat16:
            r["matches"] = False
            r["errors"].append(f"L{lid} dtype {k.dtype} != bf16")
    return r


# =====================================================================
# Operator Inventory
# =====================================================================
def collect_operator_inventory(model) -> list[dict]:
    inv = []

    def add(mod, proj, calls):
        w = proj.weight
        inv.append({"module": mod, "weight_shape": str(list(w.shape)),
                    "in_features": proj.in_features, "out_features": proj.out_features,
                    "dtype": str(w.dtype), "num_parameters": w.numel(),
                    "calls_per_infer": calls})

    vlm_text = model.vlm_with_expert.get_vlm_model().text_model
    for i, layer in enumerate(vlm_text.layers):
        for pn in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            add(f"vlm.layer_{i}.self_attn.{pn}", getattr(layer.self_attn, pn), "1prefill+10denoise")
        for pn in ["gate_proj", "down_proj", "up_proj"]:
            if hasattr(layer.mlp, pn):
                add(f"vlm.layer_{i}.mlp.{pn}", getattr(layer.mlp, pn), "1prefill+10denoise")
    expert = model.vlm_with_expert.lm_expert
    for i, layer in enumerate(expert.layers):
        for pn in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            add(f"expert.layer_{i}.self_attn.{pn}", getattr(layer.self_attn, pn), "10denoise")
        for pn in ["gate_proj", "down_proj", "up_proj"]:
            if hasattr(layer.mlp, pn):
                add(f"expert.layer_{i}.mlp.{pn}", getattr(layer.mlp, pn), "10denoise")
    for name, proj in [("state_proj", model.state_proj),
                       ("action_in_proj", model.action_in_proj),
                       ("action_out_proj", model.action_out_proj),
                       ("action_time_mlp_in", model.action_time_mlp_in),
                       ("action_time_mlp_out", model.action_time_mlp_out)]:
        add(f"projection.{name}", proj, "1" if "state" in name else "10")
    return inv


# =====================================================================
# 模型设备分离 — 按 feature_interface.h 契约
# =====================================================================
def split_vlm_expert(model, vlm_device: str, expert_device: str):
    """
    将 VLM 和 Expert 放置到不同设备:
      - VLM (含 Vision Encoder, VLM Transformer) → vlm_device
      - Expert (含 lm_expert, action projections) → expert_device

    对应 feature_interface.h 契约:
      GPU(VLM) → KV cache → CPU(Expert)

    返回 device 映射 dict.
    """
    if vlm_device == expert_device:
        model.to(vlm_device)
        return {"vlm": vlm_device, "expert": expert_device}

    print(f"\n  异构执行: VLM={vlm_device}, Expert={expert_device}")

    # 1) VLM 部分 → vlm_device
    model.vlm_with_expert.vlm.to(vlm_device)
    model.vlm_with_expert.processor.tokenizer  # 不需要移动

    # 2) Expert 部分 → expert_device
    model.vlm_with_expert.lm_expert.to(expert_device)

    # 3) Projection layers 分别放置:
    #    用于 prefix 阶段 (embed_prefix) → vlm_device
    model.state_proj.to(vlm_device)

    #    用于 suffix 阶段 (去噪) → expert_device
    model.action_in_proj.to(expert_device)
    model.action_out_proj.to(expert_device)
    model.action_time_mlp_in.to(expert_device)
    model.action_time_mlp_out.to(expert_device)

    return {"vlm": vlm_device, "expert": expert_device}


# =====================================================================
# Monkey-patch — 按接口契约分离 VLM prefill + Expert 去噪
# =====================================================================
def apply_patches(vlm_device: str, expert_device: str):
    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching

    _prof_ctx.vlm_dev = vlm_device
    _prof_ctx.expert_dev = expert_device
    split = (vlm_device != expert_device)

    orig_sample = VLAFlowMatching.sample_actions

    @functools.wraps(orig_sample)
    def patched_sample(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        is_first = (_prof_ctx.total.calls == 0)

        # ── Phase 1: embed_prefix (在 VLM 设备上) ──
        with _prof_ctx.make_timer(_prof_ctx.total):
            with _prof_ctx.make_timer(_prof_ctx.prefix_embed):
                # 确保 prefix 相关在 VLM 设备
                prefix_embs, prefix_pad, prefix_att = self.embed_prefix(
                    images, img_masks, lang_tokens, lang_masks, state=state
                )
                if is_first:
                    print(f"\n  [Baseline] prefix_len={prefix_pad.shape[1]}, embeds={list(prefix_embs.shape)}")

            # ── Phase 2: VLM prefill (在 VLM 设备上) ──
            with _prof_ctx.make_timer(_prof_ctx.vlm_prefill):
                from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
                att_2d = make_att_2d_masks(prefix_pad, prefix_att)
                pos = torch.cumsum(prefix_pad, dim=1) - 1
                _, past_kv = self.vlm_with_expert.forward(
                    attention_mask=att_2d, position_ids=pos,
                    past_key_values=None, inputs_embeds=[prefix_embs, None],
                    use_cache=self.config.use_cache, fill_kv_cache=True,
                )
            _prof_ctx.kv_report = validate_kv_cache(past_kv, prefix_pad.shape[1])

            # ── Phase 2.5: 跨设备 KV 传输 (如果 VLM 和 Expert 在不同设备) ──
            if split:
                with _prof_ctx.make_timer(_prof_ctx.kv_transfer):
                    # 将 KV cache 复制到 expert 设备 (对应 feature_interface.h 双缓冲协议)
                    cpu_kv = {}
                    for lid in sorted(past_kv.keys()):
                        cpu_kv[lid] = {
                            "key_states": past_kv[lid]["key_states"].to(expert_device, non_blocking=True),
                            "value_states": past_kv[lid]["value_states"].to(expert_device, non_blocking=True),
                        }
                    # 确保传输完成
                    if expert_device == "cuda" or vlm_device == "cuda":
                        torch.cuda.synchronize()
                past_kv = cpu_kv
                # 同时将 prefix_pad 也传到 expert 设备 (后面去噪要用)
                prefix_pad = prefix_pad.to(expert_device)

            # ── Phase 3: 去噪 (在 Expert 设备上) ──
            bsize = state.shape[0]
            device = expert_device if split else vlm_device
            if noise is None:
                actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
                noise = self.sample_noise(actions_shape, expert_device if split else vlm_device)
            num_steps, dt = self.config.num_steps, -1.0 / self.config.num_steps
            x_t = noise

            with _prof_ctx.make_timer(_prof_ctx.denoise_total):
                for step in range(num_steps):
                    time_tensor = torch.tensor(1.0 + step * dt, dtype=torch.float32, device=device).expand(bsize)
                    with _prof_ctx.make_timer(_prof_ctx.denoise_steps[step]):
                        v_t = self._baseline_denoise_split(prefix_pad, past_kv, x_t, time_tensor, expert_device, split)
                    x_t = x_t + dt * v_t

        # 记录采样
        this_call_ms = _prof_ctx.total.total_ms - _prof_ctx._prev_cumulative_ms
        _prof_ctx._prev_cumulative_ms = _prof_ctx.total.total_ms
        _prof_ctx.total_samples.append(this_call_ms)

        # 保存动作
        ac = x_t.detach().cpu()
        if is_first:
            _prof_ctx.first_action_chunk = ac
            print(f"\n  [Baseline] ✅ Action Chunk: {list(ac.shape)}, "
                  f"range [{ac.min().item():.4f}, {ac.max().item():.4f}], mean={ac.mean().item():.6f}")
        return x_t

    # ── 去噪步补丁 ──
    orig_denoise = VLAFlowMatching.denoise_step

    @functools.wraps(orig_denoise)
    def patched_denoise(self, prefix_pad, past_kv, x_t, timestep, expert_device=None, split=False):
        dev = expert_device if split else (vlm_device if hasattr(_prof_ctx, 'vlm_dev') else "cuda")
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

        # embed_suffix 在 expert 设备上
        suffix_embs, suffix_pad, suffix_att = self.embed_suffix(x_t, timestep)
        sl, bs, pl = suffix_pad.shape[1], prefix_pad.shape[0], prefix_pad.shape[1]
        prefix_pad_2d = prefix_pad[:, None, :].expand(bs, sl, pl)
        suffix_att_2d = make_att_2d_masks(suffix_pad, suffix_att)
        full_att = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
        pos = torch.sum(prefix_pad, dim=-1)[:, None] + torch.cumsum(suffix_pad, dim=1) - 1

        # 关键: 当 split, past_kv 已经在 expert_device 上
        outs, _ = self.vlm_with_expert.forward(
            attention_mask=full_att, position_ids=pos,
            past_key_values=past_kv,
            inputs_embeds=[None, suffix_embs],
            use_cache=self.config.use_cache, fill_kv_cache=False,
        )
        suffix_out = outs[1][:, -self.config.chunk_size:].to(dtype=torch.float32)
        with _prof_ctx.make_timer(_prof_ctx.action_out):
            return self.action_out_proj(suffix_out)

    VLAFlowMatching.sample_actions = patched_sample
    VLAFlowMatching._baseline_denoise_split = patched_denoise


# =====================================================================
# 评测运行器
# =====================================================================
def run_eval(suite_list: list, n_episodes: int, vlm_device: str, empty_cameras: int, output_dir: str,
             n_action_steps: int = 10) -> dict:
    """逐一跑每个 suite, 捕获 lerobot-eval 的成功率."""
    from lerobot.scripts.lerobot_eval import eval_main
    import glob as glob_mod

    # 保存原始 sys.argv 和 cwd
    orig_argv = sys.argv.copy()
    orig_cwd = os.getcwd()
    suite_results = {}

    for suite in suite_list:
        print(f"\n{'=' * 72}")
        print(f"  评测: suite={suite}, n_episodes={n_episodes}, device={vlm_device}")
        print(f"{'=' * 72}")

        # 将输出定向到已知目录
        suite_out = os.path.join(output_dir, "eval", suite)
        os.makedirs(suite_out, exist_ok=True)

        sys.argv = [
            "lerobot-eval",
            f"--policy.path=lerobot/smolvla_libero",
            f"--env.type=libero",
            f"--env.task={suite}",
            f"--eval.batch_size=1",
            f"--eval.n_episodes={n_episodes}",
            f"--policy.device={vlm_device}",
            f"--policy.empty_cameras={empty_cameras}",
            f"--policy.n_action_steps={n_action_steps}",
            "--output_dir=" + suite_out,
            f'--env.camera_name_mapping={{"agentview_image": "camera1", "robot0_eye_in_hand_image": "camera2"}}',
        ]
        try:
            eval_main()
        except SystemExit:
            pass

        # 解析 eval_info.json (递归搜索)
        info_files = sorted(
            Path(suite_out).rglob("eval_info.json"),
            key=lambda p: os.path.getmtime(p),
            reverse=True,
        )
        if info_files:
            with open(info_files[0]) as f:
                info = json.load(f)
            overall = info.get("overall", {})
            suite_results[suite] = {
                "pc_success": overall.get("pc_success", float("nan")),
                "avg_sum_reward": overall.get("avg_sum_reward", float("nan")),
                "n_episodes": overall.get("n_episodes", 0),
                "eval_s": overall.get("eval_s", 0),
                "eval_ep_s": overall.get("eval_ep_s", 0),
            }
            print(f"  ✓ {suite}: pc_success={suite_results[suite]['pc_success']:.1f}%")
        else:
            # fallback: 从配置文件获取默认输出路径
            fallback_roots = sorted(
                Path("outputs/eval").rglob("eval_info.json"),
                key=lambda p: os.path.getmtime(p),
                reverse=True,
            )
            if fallback_roots:
                with open(fallback_roots[0]) as f:
                    info = json.load(f)
                overall = info.get("overall", {})
                suite_results[suite] = {
                    "pc_success": overall.get("pc_success", float("nan")),
                    "avg_sum_reward": overall.get("avg_sum_reward", float("nan")),
                    "n_episodes": overall.get("n_episodes", 0),
                    "eval_s": overall.get("eval_s", 0),
                    "eval_ep_s": overall.get("eval_ep_s", 0),
                }
                print(f"  ✓ {suite} (fallback): pc_success={suite_results[suite]['pc_success']:.1f}%")
            else:
                print(f"  ⚠ {suite}: eval_info.json 未找到")
                suite_results[suite] = {"pc_success": float("nan"), "error": "eval_info.json not found"}

    sys.argv = orig_argv
    return suite_results


# =====================================================================
# 主入口
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description="SmolVLA 基线评测 + Profiling (B0 / M2 异构原型)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📦 评测范围
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  --suite <suite1> [suite2 ...]    可选 1~N 个 suite 名 (默认 libero_spatial):
                                  libero_spatial, libero_object, libero_goal, libero_10, libero_90
  --n_episodes <N>    每个子任务跑 N 轮 (默认 10)

  例: --suite libero_spatial libero_object --n_episodes 5

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💻 设备选择
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  --vlm-device    cuda|cpu      VLM backbone 跑在哪 (默认 cuda)
  --expert-device cuda|cpu      Action Expert 跑在哪 (默认 cuda)
  CUDA_VISIBLE_DEVICES=0        选第几张 GPU

  组合含义:
    cuda + cuda   → 全 GPU 基线 (B0)
    cuda + cpu    → M2 异构原型 (GPU→VLM, CPU→Expert)
    cpu  + cpu    → 全 CPU (调试)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚡ 快速上手
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  # 1) 最简命令 (全 GPU, 跑 libero_spatial, 每任务 10 轮)
  CUDA_VISIBLE_DEVICES=0 python baseline_profile.py --suite libero_spatial --n_episodes 10

  # 2) 多个 suite (结果汇总表)
  CUDA_VISIBLE_DEVICES=0 python baseline_profile.py --suite libero_spatial libero_object libero_goal --n_episodes 10

  # 3) M2 异构 (GPU→VLM, CPU→Expert)
  CUDA_VISIBLE_DEVICES=0 python baseline_profile.py --vlm-device cuda --expert-device cpu --suite libero_spatial --n_episodes 10

  # 4) 只输出算子清单 (不需要 GPU)
  python baseline_profile.py --inventory_only

  # 5) 纯评测不用 profiling timer
  CUDA_VISIBLE_DEVICES=0 python baseline_profile.py --suite libero_spatial --no-profile
""".strip(),
    )
    parser.add_argument("--vlm-device", default="cuda", choices=["cuda", "cpu"],
                        help="VLM 运行设备 (默认 cuda)")
    parser.add_argument("--expert-device", default="cuda", choices=["cuda", "cpu"],
                        help="Expert 运行设备 (默认 cuda)")
    parser.add_argument("--suite", nargs="+", default=["libero_spatial"],
                        metavar="SUITE",
                        help="LIBERO suite 名, 空格分隔写 1~N 个. 例: --suite libero_spatial libero_object")
    parser.add_argument("--n_episodes", type=int, default=10,
                        help="每子任务的 episode 数 (默认 10)")
    parser.add_argument("--empty_cameras", type=int, default=0,
                        help="补空白相机数 (默认 0, 与模型训练配置一致)")
    parser.add_argument("--n_action_steps", type=int, default=10,
                        help="每控制周期执行的动作步数 (默认 10, 和论文评估一致)")
    parser.add_argument("--output_dir", default="./output/baseline",
                        help="输出目录")
    parser.add_argument("--profile", action="store_true", default=True,
                        help="启用 profiling (默认)")
    parser.add_argument("--no-profile", action="store_false", dest="profile",
                        help="禁用 profiling")
    parser.add_argument("--inventory_only", action="store_true",
                        help="只输出 operator_inventory.csv")

    args = parser.parse_args()

    output_dir = args.output_dir
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_DIR, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # ── 环境 ──
    for k, v in [("MUJOCO_GL", "egl"), ("HF_ENDPOINT", "https://hf-mirror.com"),
                 ("HF_HUB_DISABLE_XET", "1")]:
        os.environ.setdefault(k, v)

    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    dummy_cfg = SmolVLAConfig(
        vlm_model_name="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        load_vlm_weights=True, attention_mode="cross_attn",
        num_vlm_layers=16, self_attn_every_n_layers=2,
        expert_width_multiplier=0.75,
        max_state_dim=32, max_action_dim=32,
        chunk_size=50, num_steps=10, use_cache=True,
        add_image_special_tokens=False, prefix_length=-1,
        resize_imgs_with_padding=(512, 512),
    )

    # ── Step 1: Operator Inventory ──
    print("=" * 72)
    print("  Step 1/3: 采集 Operator Inventory")
    print("=" * 72)
    dm = VLAFlowMatching(dummy_cfg)
    inv = collect_operator_inventory(dm)
    inv_path = os.path.join(output_dir, "operator_inventory.csv")
    keys = ["module", "weight_shape", "in_features", "out_features",
            "dtype", "num_parameters", "calls_per_infer"]
    with open(inv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=keys).writeheader()
        csv.DictWriter(f, fieldnames=keys).writerows(inv)
    total_p = sum(i["num_parameters"] for i in inv)
    print(f"  → {inv_path} ({len(inv)} 个线性层, {total_p/1e6:.1f}M 参数)")
    del dm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.inventory_only:
        return

    # ── Step 2: 应用 Profiling Patch (设备感知) ──
    if args.profile:
        print("\n  Step 2/3: 应用 Profiling Patch")
        apply_patches(vlm_device=args.vlm_device, expert_device=args.expert_device)
        # 设置 profiling 上下文设备信息
        _prof_ctx.vlm_dev = args.vlm_device
        _prof_ctx.expert_dev = args.expert_device
        print(f"  执行模式: VLM={args.vlm_device}, Expert={args.expert_device}")

    # ── Step 3: 运行评测 ──
    # 同时支持空格分隔 (nargs) 和逗号分隔 (用户习惯)
    suite_list = []
    for s in args.suite:
        suite_list.extend([x.strip() for x in s.split(",")])
    print(f"\n  Step 3/3: 评测 — {len(suite_list)} suite(s), n_episodes={args.n_episodes}")
    print(f"  Suite: {', '.join(suite_list)}")
    print("=" * 72)

    suite_results = run_eval(suite_list, args.n_episodes, args.vlm_device, args.empty_cameras, output_dir,
                             n_action_steps=args.n_action_steps)

    # ── Step 4: 成功率汇总表 ──
    print()
    print("=" * 72)
    print("  SUCCESS RATE SUMMARY")
    print("=" * 72)
    print(f"  {'Suite':<30} {'Success Rate':<15} {'Avg Reward':<15} {'Time(s)':<12}")
    print(f"  {'-'*30} {'-'*15} {'-'*15} {'-'*12}")

    overall_successes = []
    for suite in suite_list:
        r = suite_results.get(suite, {})
        pc = r.get("pc_success", float("nan"))
        avg_r = r.get("avg_sum_reward", float("nan"))
        et = r.get("eval_s", float("nan"))
        overall_successes.append(pc)
        print(f"  {suite:<30} {pc:<15.1f} {avg_r:<15.2f} {et:<12.1f}")

    if len(suite_list) > 1:
        valid = [s for s in overall_successes if not np.isnan(s)]
        avg_pc = np.mean(valid) if valid else float("nan")
        print(f"  {'─'*30} {'─'*15} {'─'*15} {'─'*12}")
        print(f"  {'AVERAGE':<30} {avg_pc:<15.1f}")
        print(f"  共 {len(suite_list)} 个 suite, {sum(r.get('n_episodes', 0) for r in suite_results.values())} episodes")

    # ── Step 5: Profiling 报告 ──
    if args.profile and _prof_ctx.total.calls > 0:
        print()
        print(_prof_ctx.print_report())

        # 保存 JSON
        results = {
            "config": {
                "vlm_device": args.vlm_device,
                "expert_device": args.expert_device,
                "suite": suite_list,
                "n_episodes": args.n_episodes,
            },
            "success_rate": {s: suite_results.get(s, {}) for s in suite_list},
            "profiling": {
                "n_calls": _prof_ctx.total.calls,
                "total_ms_avg": float(torch.tensor(_prof_ctx.total_samples).mean()) if _prof_ctx.total_samples else 0,
                "total_ms_samples": [float(x) for x in _prof_ctx.total_samples],
                "phases": {
                    "embed_prefix": {"total_ms": _prof_ctx.prefix_embed.total_ms, "calls": _prof_ctx.prefix_embed.calls},
                    "vlm_prefill": {"total_ms": _prof_ctx.vlm_prefill.total_ms, "calls": _prof_ctx.vlm_prefill.calls},
                    "kv_transfer": {"total_ms": _prof_ctx.kv_transfer.total_ms, "calls": _prof_ctx.kv_transfer.calls},
                    "denoise_steps_ms": [t.total_ms for t in _prof_ctx.denoise_steps],
                    "denoise_total_ms": _prof_ctx.denoise_total.total_ms,
                    "action_out": {"total_ms": _prof_ctx.action_out.total_ms, "calls": _prof_ctx.action_out.calls},
                },
                "kv_cache": {
                    "matches_spec": _prof_ctx.kv_report["matches"] if _prof_ctx.kv_report else False,
                    "layers": _prof_ctx.kv_report["layers_found"] if _prof_ctx.kv_report else 0,
                    "prefix_len": _prof_ctx.kv_report["prefix_len"] if _prof_ctx.kv_report else 0,
                    "total_bytes": _prof_ctx.kv_report["kv_bytes"] if _prof_ctx.kv_report else 0,
                },
                "action_chunk": None,
            },
        }
        if _prof_ctx.first_action_chunk is not None:
            a = _prof_ctx.first_action_chunk.float()
            results["profiling"]["action_chunk"] = {
                "shape": list(a.shape),
                "dtype": str(_prof_ctx.first_action_chunk.dtype),
                "min": float(a.min()),
                "max": float(a.max()),
                "mean": float(a.mean()),
                "std": float(a.std()),
                "has_nan": bool(torch.isnan(a).any()),
                "has_inf": bool(torch.isinf(a).any()),
            }

        json_path = os.path.join(output_dir, "baseline_results.json")
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  详细数据已保存到: {json_path}")
    elif args.profile:
        print("\n  [Profiling] 未捕获到 sample_actions 调用")


if __name__ == "__main__":
    main()
