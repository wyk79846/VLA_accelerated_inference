# evaluator.py — SmolVLA 统一评测框架 (所有变体共用)
# 提供: 契约常量, CUDA计时, KV验证, Operator Inventory, LIBERO评测运行器

import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
LEROBOT_SRC = os.path.join(PROJECT_DIR, "..", "lerobot", "src")
sys.path.insert(0, os.path.abspath(LEROBOT_SRC))


# =====================================================================
# 统一固定参数 (Task 0 — 环境冻结)
# =====================================================================
SEED = 1000                # 随机种子
WARMUP_STEPS = 3           # warm-up 轮数 (不计入统计)

# =====================================================================
# 契约常量 (feature_interface.h v2.0)
# =====================================================================
VLM_NUM_LAYERS = 16
VLM_NUM_KV_HEADS = 5
VLM_HEAD_DIM = 64
MAX_PREFIX_LEN = 2048
KV_STORAGE_SHAPE = [VLM_NUM_LAYERS, 2, MAX_PREFIX_LEN, VLM_NUM_KV_HEADS, VLM_HEAD_DIM]
KV_DTYPE = torch.bfloat16


# =====================================================================
# CUDA 计时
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


class CudaTimer:
    def __init__(self, slot: TimingSlot):
        self.slot = slot
    def __enter__(self):
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.start.record()
        return self
    def __exit__(self, *args):
        self.end.record()
        self.end.synchronize()
        self.slot.record(self.start.elapsed_time(self.end))


# =====================================================================
# Profiling Context
# =====================================================================
class ProfilingContext:
    def __init__(self):
        self.reset()

    def reset(self):
        self.prefix_embed = TimingSlot("embed_prefix")
        self.vlm_prefill = TimingSlot("vlm_prefill")
        self.kv_pack = TimingSlot("kv_pack_to_slot")
        self.denoise_steps = [TimingSlot(f"denoise_step_{i}") for i in range(10)]
        self.action_out = TimingSlot("action_out_proj")
        self.denoise_total = TimingSlot("denoise_total")
        self.total = TimingSlot("total")
        self.total_samples = []
        self.warmup_count = 0          # warm-up 轮数
        self.kv_report = None
        self.first_action_chunk: Optional[torch.Tensor] = None
        self._prev_cumulative_ms = 0.0
        self.variant_name = "B0"
        self.vlm_dev = "cuda"
        self.expert_dev = "cuda"

    def print_report(self):
        total_ms = self.total.total_ms
        denoise_ms = self.denoise_total.total_ms or sum(t.total_ms for t in self.denoise_steps)
        calls = self.total.calls
        lines = []
        lines.append("=" * 72)
        lines.append(f"  PROFILING REPORT ({self.variant_name}, VLM={self.vlm_dev}, Expert={self.expert_dev})")
        lines.append("=" * 72)
        lines.append(f"  SEED={SEED}, WARMUP={WARMUP_STEPS} (skipped {self.warmup_count} warm-up calls)")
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
        for name, s in [("prefix_embed", self.prefix_embed), ("vlm_prefill", self.vlm_prefill)]:
            p = s.total_ms / total_ms * 100 if total_ms else 0
            lines.append(f"  {name:<28} {s.total_ms:<12.1f} {s.avg_ms:<14.2f} {s.calls:<6} {p:<8.1f}%")
        if self.kv_pack.calls > 0:
            p = self.kv_pack.total_ms / total_ms * 100 if total_ms else 0
            lines.append(f"  {'kv_pack_to_slot':<28} {self.kv_pack.total_ms:<12.1f} {self.kv_pack.avg_ms:<14.2f} {self.kv_pack.calls:<6} {p:<8.1f}%")
        for t in self.denoise_steps:
            p = t.total_ms / total_ms * 100 if total_ms else 0
            lines.append(f"  {t.label:<28} {t.total_ms:<12.1f} {t.avg_ms:<14.2f} {t.calls:<6} {p:<8.1f}%")
        p = self.action_out.total_ms / total_ms * 100 if total_ms else 0
        lines.append(f"  {'action_out_proj':<28} {self.action_out.total_ms:<12.1f} {self.action_out.avg_ms:<14.2f} {self.action_out.calls:<6} {p:<8.1f}%")
        lines.append(f"  {'─'*72}")
        lines.append(f"  TOTAL:{self.total.total_ms:.1f} ms ({self.total.calls} calls)")
        if self.first_action_chunk is not None:
            a = self.first_action_chunk.float()
            lines.append(f"\n  ── Action Chunk 验证 ──")
            lines.append(f"  shape:  {list(a.shape)}")
            lines.append(f"  dtype:  {self.first_action_chunk.dtype}")
            lines.append(f"  范围:   {a.min().item():.4f} ~ {a.max().item():.4f}")
            lines.append(f"  mean:   {a.mean().item():.6f}")
            lines.append(f"  NaN:    {torch.isnan(a).any().item()}")
            lines.append(f"  Inf:    {torch.isinf(a).any().item()}")
        if self.kv_report:
            v = self.kv_report
            lines.append(f"\n  ── KV Cache 验证 (feature_interface.h v2.0) ──")
            lines.append(f"  storage: [16, 2, 2048, 5, 64] bf16 ({v['total_storage_bytes']/1024/1024:.2f} MB max)")
            if v["matches"]:
                lines.append(f"  ✓ 契约匹配: {v['layers_found']}层, 每层K/V [{v['prefix_len']}, 5, 64] bf16")
                lines.append(f"  KV有效载荷: {v['valid_bytes']/1024/1024:.2f} MB (prefix_len={v['prefix_len']})")
            else:
                lines.append(f"  ✗ 不匹配: {v['errors']}")
        lines.append("\n" + "=" * 72)
        return "\n".join(lines)


# =====================================================================
# KV Cache 验证
# =====================================================================
def validate_kv_cache(past_key_values: dict, P: int) -> dict:
    exp = [1, P, VLM_NUM_KV_HEADS, VLM_HEAD_DIM]
    r = {"layers_found": len(past_key_values), "expected_layers": VLM_NUM_LAYERS,
         "matches": True, "prefix_len": P, "valid_bytes": 0,
         "total_storage_bytes": VLM_NUM_LAYERS * 2 * MAX_PREFIX_LEN * VLM_NUM_KV_HEADS * VLM_HEAD_DIM * 2,
         "errors": []}
    for lid in sorted(past_key_values.keys()):
        k, v = past_key_values[lid]["key_states"], past_key_values[lid]["value_states"]
        r["valid_bytes"] += k.numel() * k.element_size() + v.numel() * v.element_size()
        for nm, t in [("K", k), ("V", v)]:
            if list(t.shape) != exp:
                r["matches"] = False; r["errors"].append(f"L{lid} {nm}: {list(t.shape)} != {exp}")
        if k.dtype != KV_DTYPE:
            r["matches"] = False; r["errors"].append(f"L{lid} dtype {k.dtype} != bf16")
    if len(past_key_values) != VLM_NUM_LAYERS:
        r["matches"] = False; r["errors"].append(f"layers: {len(past_key_values)} != {VLM_NUM_LAYERS}")
    return r


def pack_kv_to_slot_layout(past_key_values: dict, P: int, device: str = "cpu") -> torch.Tensor:
    slot = torch.zeros(KV_STORAGE_SHAPE, dtype=KV_DTYPE, device=device)
    for lid in sorted(past_key_values.keys()):
        k = past_key_values[lid]["key_states"]
        v = past_key_values[lid]["value_states"]
        slot[lid, 0, :P] = k.squeeze(0)
        slot[lid, 1, :P] = v.squeeze(0)
    return slot


def kv_slot_to_dict(slot: torch.Tensor, P: int, device: str = "cpu") -> dict:
    """从 [16,2,2048,5,64] slot 解包回 dict, 用于 denoise_step"""
    d = {}
    for lid in range(VLM_NUM_LAYERS):
        k = slot[lid, 0, :P].unsqueeze(0).contiguous().to(device)
        v = slot[lid, 1, :P].unsqueeze(0).contiguous().to(device)
        d[lid] = {"key_states": k, "value_states": v}
    return d


# =====================================================================
# Operator Inventory
# =====================================================================
def collect_operator_inventory(model) -> list[dict]:
    inv = []
    def add(mod, proj, calls):
        w = proj.weight
        inv.append({"module": mod, "weight_shape": str(list(w.shape)),
                    "in_features": proj.in_features, "out_features": proj.out_features,
                    "dtype": str(w.dtype), "num_parameters": w.numel(), "calls_per_infer": calls})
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


def save_operator_inventory(inventory: list[dict], path: str):
    keys = ["module", "weight_shape", "in_features", "out_features", "dtype", "num_parameters", "calls_per_infer"]
    with open(path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=keys).writeheader()
        csv.DictWriter(f, fieldnames=keys).writerows(inventory)
    print(f"  → {path} ({len(inventory)} 个线性层)")


# =====================================================================
# LIBERO 评测运行器
# =====================================================================
def run_libero(suite_list: list, n_episodes: int, device: str,
               empty_cameras: int = 0, n_action_steps: int = 10,
               output_dir: str = None) -> dict:
    from lerobot.scripts.lerobot_eval import eval_main
    orig_argv = sys.argv.copy()
    if output_dir is None:
        output_dir = os.path.join(PROJECT_DIR, "output")
    suite_results = {}

    for suite in suite_list:
        print(f"\n{'=' * 72}")
        print(f"  评测: suite={suite}, n_episodes={n_episodes}, device={device}")
        print(f"{'=' * 72}")
        suite_out = os.path.join(output_dir, "eval", suite)
        os.makedirs(suite_out, exist_ok=True)

        sys.argv = [
            "lerobot-eval",
            f"--policy.path=lerobot/smolvla_libero",
            f"--env.type=libero",
            f"--env.task={suite}",
            f"--eval.batch_size=1",
            f"--eval.n_episodes={n_episodes}",
            f"--policy.device={device}",
            f"--policy.empty_cameras={empty_cameras}",
            f"--policy.n_action_steps={n_action_steps}",
            f"--seed={SEED}",
            "--output_dir=" + suite_out,
            f'--env.camera_name_mapping={{"agentview_image": "camera1", "robot0_eye_in_hand_image": "camera2"}}',
        ]
        try:
            eval_main()
        except SystemExit:
            pass

        info_files = sorted(Path(suite_out).rglob("eval_info.json"),
                            key=lambda p: os.path.getmtime(p), reverse=True)
        if info_files:
            with open(info_files[0]) as f:
                overall = json.load(f).get("overall", {})
            suite_results[suite] = {"pc_success": overall.get("pc_success", float("nan")),
                                    "avg_sum_reward": overall.get("avg_sum_reward", float("nan")),
                                    "n_episodes": overall.get("n_episodes", 0),
                                    "eval_s": overall.get("eval_s", 0)}
            print(f"  ✓ {suite}: pc_success={suite_results[suite]['pc_success']:.1f}%")
        else:
            fallback = sorted(Path("outputs/eval").rglob("eval_info.json"),
                              key=lambda p: os.path.getmtime(p), reverse=True)
            if fallback:
                with open(fallback[0]) as f:
                    overall = json.load(f).get("overall", {})
                suite_results[suite] = {"pc_success": overall.get("pc_success"), "avg_sum_reward": overall.get("avg_sum_reward"),
                                        "n_episodes": overall.get("n_episodes", 0), "eval_s": overall.get("eval_s", 0)}
                print(f"  ✓ {suite} (fallback): pc_success={suite_results[suite]['pc_success']:.1f}%")
            else:
                print(f"  ⚠ {suite}: eval_info.json 未找到")
                suite_results[suite] = {"pc_success": float("nan"), "error": "not found"}

    sys.argv = orig_argv
    return suite_results


def print_success_summary(suite_list: list, suite_results: dict):
    print("\n" + "=" * 72)
    print("  SUCCESS RATE SUMMARY")
    print("=" * 72)
    print(f"  {'Suite':<30} {'Success Rate':<15} {'Avg Reward':<15} {'Time(s)':<12}")
    print(f"  {'-'*30} {'-'*15} {'-'*15} {'-'*12}")
    successes = []
    for suite in suite_list:
        r = suite_results.get(suite, {})
        pc, avg_r, et = r.get("pc_success", float("nan")), r.get("avg_sum_reward", float("nan")), r.get("eval_s", float("nan"))
        successes.append(pc)
        print(f"  {suite:<30} {pc:<15.1f} {avg_r:<15.2f} {et:<12.1f}")
    if len(suite_list) > 1:
        valid = [s for s in successes if not np.isnan(s)]
        print(f"  {'─'*30} {'─'*15} {'─'*15} {'─'*12}")
        print(f"  {'AVERAGE':<30} {np.mean(valid):<15.1f}" if valid else "")
