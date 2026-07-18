# SmolVLA-450M 模型分区

## 1. Vision Encoder (SigLIP)

| 属性 | 值 |
|------|------|
| 模型 | SmolVLMVisionTransformer |
| image_size | 512 |
| patch_size | 16 |
| 每图 patch 数 | 1024 (32×32) |
| 隐藏维度 | 768 |
| 层数 | 12 |
| intermediate_size | 3072 |
| 参数 | 部分 VLM |
| dtype | bf16 |
| **输入** | `[B, 3, 512, 512]` float32 |
| **输出** | `[B, 1024, 768]` bf16 |
| **→ 经 Connector 后** | `[B, ~64, 960]` bf16 |

> **注**: Connector (pixel_shuffle) 将 1024 个 patch 降采样为 ~64 个 visual token。

---

## 2. VLM Transformer (SmolVLM2-500M)

| 属性 | 值 |
|------|------|
| 层数 | **16** (原始 32 层，截取前半) |
| hidden_size | 960 |
| intermediate_size | 2560 |
| num_attention_heads | 15 |
| num_key_value_heads | 5 (GQA) |
| head_dim | 64 |
| dtype | bf16 |
| 参数 | **350.17M** |

### 输入 / 输出

| 阶段 | 输入 | 输出 |
|------|------|------|
| **prefill** (1 次) | `[B, P, 960]` bf16 | `[B, P, 960]` bf16 + KV cache |
| **denoise** (10 步) | — (None, 只用 KV) | — |

### KV Cache

- 16 层 × K+V = 32 个 tensor
- 每层: `[1, P, 5, 64]` bf16
- P ≈ 177, 有效 payload: **3.46 MB**
- 最大分配 (P=2048): **41.94 MB**

---

## 3. Action Expert (lm_expert)

| 属性 | 值 |
|------|------|
| 层数 | 16 |
| hidden_size | 720 (0.75 × VLM hidden_size) |
| intermediate_size | 2048 |
| num_attention_heads | 15 |
| num_key_value_heads | 5 |
| head_dim | 64 |
| 权重 dtype | bf16 |
| 激活 dtype | float32 |
| 参数 | **98.25M** |

### 层结构 (self_attn_every_n_layers=2)

| 类型 | 层索引 | q_proj | k_proj | v_proj | o_proj |
|------|--------|--------|--------|--------|--------|
| **self_attn** | 0,2,4,…,14 | [960, 720] | [320, 720] | [320, 720] | [720, 960] |
| **cross_attn** | 1,3,5,…,15 | [960, 720] | [320, 320] | [320, 320] | [720, 960] |

> **self_attn**: 对 suffix 做自注意力, k/v 输入来自 expert hidden (720→320)
> **cross_attn**: 对 VLM prefix KV 做投影, k/v 输入来自 VLM KV (320→320)

### 输入 / 输出

| 阶段 | 输入 | 输出 |
|------|------|------|
| **denoise** (10 步) | `[B, 50, 720]` float32 | `[B, 50, 720]` float32 |

---

## 4. Projection Layers (Action Head)

| 模块 | 权重 shape | 输入 → 输出 | 所属侧 |
|------|-----------|------------|--------|
| state_proj | [960, 32] | `[B, 32]` → `[B, 960]` | **VLM** (prefix) |
| action_in_proj | [720, 32] | `[B, 50, 32]` → `[B, 50, 720]` | Expert (suffix) |
| action_out_proj | [32, 720] | `[B, 50, 720]` → `[B, 50, 32]` | Expert (suffix) |
| action_time_mlp_in | [720, 1440] | `[B, 50, 1440]` → `[B, 50, 720]` | Expert (suffix) |
| action_time_mlp_out | [720, 720] | `[B, 50, 720]` → `[B, 50, 720]` | Expert (suffix) |

> 所有 projection 层 dtype 均为 **float32**。
> state_proj 属于 prefix 阶段（将 state 映射到 VLM embedding 空间），其余属于 Expert 侧。

---

## 5. 参数量汇总

| 模块 | 参数量 | 占比 |
|------|--------|:----:|
| VLM (VLM Backbone + Vision Encoder) | 350.17M | 78% |
| Expert (lm_expert) | 98.25M | 22% |
| **总计** | **~448.4M** | 100% |
