# GPU-VLM ↔ CPU-Expert 接口契约文档 (M2 System)

> **文档状态**: v1.0 | 2026-07-10
> **适用范围**: SmolVLA-450M (SmolVLM2-500M backbone) × Action Expert
> **对应头文件**: `feature_interface.h`
> **负责人**: [你的名字] (GPU 侧) / [搭档名字] (CPU 侧)

---

## 目录

1. [核心原则](#1-核心原则)
2. [传输内容：VLM Prefix KV Cache](#2-传输内容vlm-prefix-kv-cache)
3. [KV Cache 结构详解](#3-kv-cache-结构详解)
4. [双缓冲协议](#4-双缓冲协议)
5. [CPU Expert 访问模式](#5-cpu-expert-访问模式)
6. [协议状态机](#6-协议状态机)
7. [同步与版本控制](#7-同步与版本控制)
8. [内存与带宽预算](#8-内存与带宽预算)
9. [边界情况处理](#9-边界情况处理)
10. [附录：验证脚本](#10-附录验证脚本)

---

## 1. 核心原则

### 1.1 只传 Prefix KV Cache

GPU (VLM) 向 CPU (Expert) **只传输 prefill 阶段产生的 KV cache**。 不传其他 hidden states、不传 conditioning tokens。

**为什么只传 KV cache？**

从 `SmolVLMWithExpertModel.forward()` 的 `forward_cross_attn_layer()` 可以确认：

- 在 cross_attn 模式下，CPU Expert 在去噪步中只从 VLM 读取两样东西：
  1. **Prefix KV states** — VLM 偶数层 (self_attn) 在序列前缀部分产生的 KV，Expert 在同一层的 self_attn 中拼接到序列开头
  2. **Prefix KV states** — VLM 奇数层 (cross_attn) 通过 Expert 的 k_proj/v_proj 投影作为注意力目标

- 两样东西是**同一个数据源**：VLM 所有 16 层的 prefix K 和 V tensors。
- 两样是**只读的**：Expert 只读 prefix KV，从不修改 VLM 的 KV。

> **关键洞察**：Expert 不需要 VLM 的 hiddens states、embedding、或者中间激活。VLM → Expert 的全部通信量就是这 16 层的 prefix KV cache。

### 1.2 什么不传

| 不传输 | 原因 |
|--------|------|
| Expert 自注意力产生的 KV (去噪步中增长) | CPU 自行管理，不需要跨设备传输 |
| `state_proj` / `action_in_proj` / `action_time_mlp` 的中间激活 | CPU 侧无需调用这些层，它们已编码进 suffix_embs |
| VLM 的 vision encoder 输出 | 已经编码到 prefix KV 中 |
| 语言 embedding | 已经编码到 prefix KV 中 |
| KV cache 以外的 hidden states | CPU 侧用不到 |

---

## 2. 传输内容：VLM Prefix KV Cache

### 2.1 总览

```
GPU VLM Prefill 输出:
  16 layers × (K + V) = 32 tensors
  每层: [1, P, 5, 64] bf16
  Total: 2.75 MB (P=141) ~ 41.9 MB (P=2048 最大分配)

  ┌─ K: key states  [batch=1, seq_len=P, n_kv_heads=5, head_dim=64]
  └─ V: value states [batch=1, seq_len=P, n_kv_heads=5, head_dim=64]
```

### 2.2 Prefix 长度 P 估算

P 由**观测内容**决定，**不是固定值**。

SmolVLM2-500M 的 vision encoder 输出 1024 个 image patches (512×512 输入, patch_size=16)，经过 `SmolVLMConnector` (pixel_shuffle) 降采样到每张图像 **64 个 token**。

| 组态 | 图像 tokens | 语言 tokens | 状态 token | P (实际) |
|------|------------|-------------|-----------|---------|
| LIBERO (2 cameras) | 2 × 64 | ~12 | 1 | **141** |
| LIBERO (2 cams + 1 empty) | 3 × 64 | ~12 | 1 | **205** |
| 单图 + 短指令 | 1 × 64 | ~10 | 1 | **75** |
| 最大配置 (3 cams + 48 lang) | 3 × 64 | 48 | 1 | **241** |

**实际情况取决于 connector 降采样率**。目前安全上限设为 `MAX_PREFIX_LEN = 2048`，预期 Jetson 上的所有实际用例都不会超过此值。

### 2.3 dtype

| tensor | dtype | 理由 |
|--------|-------|------|
| K, V | **bfloat16** | VLM 原生精度，保持精度不降 |
| version, cycle_id | uint32 | 版本号原子操作 |
| prefix_len | uint32 | 元数据 |

> **不转 fp32**：KV 传输瓶颈在带宽，转 fp32 会翻倍传输量 (2.75 MB → 5.5 MB)。Expert 内部的 k_proj/v_proj 权重已经是 fp32，会在计算时自行转换。

---

## 3. KV Cache 结构详解

### 3.1 每层布局

```
LayerKV (size = P × 5 × 64 × sizeof(bf16) × 2):
  ┌─ k: [P, 5, 64] bf16 — num_elements = P × 320
  │      索引: k[p][h][d] = k[p * 320 + h * 64 + d]
  └─ v: [P, 5, 64] bf16 — num_elements = P × 320
         索引: v[p][h][d] = v[p * 320 + h * 64 + d]

  其中:
    p ∈ [0, P-1]       — prefix 序列位置
    h ∈ [0, 4]         — KV head 索引 (GQA, 5 KV heads)
    d ∈ [0, 63]        — head 内部维度
```

### 3.2 总包布局

```
FeaturePacket (size = 元数据 + Σ(LayerKV))
  ┌──────────────────────────────┐
  │ version        │ uint32      │
  │ cycle_id       │ uint32      │
  │ prefix_len (P) │ uint32      │
  │ padding        │ uint32      │
  ├──────────────────────────────┤
  │ layers[0].k    │ [MAX,5,64]  │  ← VLM layer 0 (self_attn)
  │ layers[0].v    │ [MAX,5,64]  │
  │ layers[1].k    │ [MAX,5,64]  │  ← VLM layer 1 (cross_attn)
  │ layers[1].v    │ [MAX,5,64]  │
  │ ...            │             │
  │ layers[15].k   │ [MAX,5,64]  │  ← VLM layer 15 (cross_attn)
  │ layers[15].v   │ [MAX,5,64]  │
  └──────────────────────────────┘

  实际使用 prefix_len = P 字节, 但 buffer 固定大小为 MAX_PREFIX_LEN 分配
```

### 3.3 VLM 各层的角色 (attention_mode="cross_attn", self_attn_every_n_layers=2)

| VLM 层 | 类型 | 在 Expert 中的角色 |
|--------|------|-------------------|
| 0 | **self_attn** | 拼接 prefix KV + suffix KV, 自注意力 |
| 1 | cross_attn | Expert 的 k_proj/v_proj 投影 VLM prefix KV |
| 2 | self_attn | 同上 |
| 3 | cross_attn | 同上 |
| ... | ... | ... |
| 14 | self_attn | 同上 |
| 15 | cross_attn | 同上 |

**self_attn 层 (偶):** Expert 的 KV 是 `cat(prefix_KV, suffix_generated_KV)` — prefix 占序列开头。

**cross_attn 层 (奇):** Expert 取 VLM 的 prefix K/V，通过 `k_proj`/`v_proj` 线性投影到 Expert 的 hidden 空间后做注意力，**不需要** Expert 自己的 suffix KV。

> **注意**: 对于 self_attn 层，Expert 在去噪步中会把自己的 suffix KV 追加到 prefix KV 后面。这个 suffix KV 是 CPU 侧自行管理的，不需要 GPU 传输。

---

## 4. 双缓冲协议

### 4.1 原理

```
Buffer[0]  ←──────── GPU 写入 ────────→ CPU 读取 (交替)
Buffer[1]  ←──────── CPU 读取 ────────→ GPU 写入 (交替)
```

两个固定内存缓冲区，`Buffer[0]` 和 `Buffer[1]`：

- **GPU 写一个 buffer 的同时，CPU 读另一个 buffer**
- 每个控制周期交换角色 (ping-pong)
- 通过**原子版本号**实现无锁同步

### 4.2 时序图

```
控制周期  N        N+1        N+2        N+3
        ┌────────┐┌────────┐┌────────┐┌────────┐
GPU:    │VFILL:0 ││VFILL:1 ││VFILL:0 ││VFILL:1 │  (VLM prefill)
        │pub v=1 ││pub v=2 ││pub v=3 ││pub v=4 │
        └────────┘└────────┘└────────┘└────────┘

CPU:    │  use v=0 v=1 │  use v=1   │  use v=2  │  (Expert denoising)
        │  (invalid)   │             │           │
        │  ┌──────────┐│┌──────────┐│┌──────────┐│
        │  │denoise   │││denoise   │││denoise   ││
        │  │step 0-9  │││step 0-9  │││step 0-9  ││
        │  │ using v=0│││ using v=1│││ using v=2││
        │  └──────────┘│└──────────┘│└──────────┘│
        └──────────────┘└───────────┘└───────────┘

周期N说明:
  - 第1个周期: 没有旧特征 (version=0)
  - CPU 可用"全噪声"或"上一步动作"作为占位, 等 GPU 产出 v=1
```

### 4.3 关键时序要求

| 阶段 | 动作 | 限制 |
|------|------|------|
| GPU: VLM prefill | 填充 Buffer[w] + 发布 version | 必须在前向传播完成后发布 |
| GPU: 发布 version | `atomic_store(version, new_val)` | memory_order_release |
| CPU: 检查 version | `atomic_load(version)` | 每次去噪步前检查（~10次） |
| CPU: 切换特征 | 检测 version 变化后读取 Buffer[r] | 在去噪步间切换（不中断去噪） |

---

## 5. CPU Expert 访问模式

### 5.1 去噪循环中的 KV 使用

```
for step in range(num_steps):    // num_steps=10
    time = 1.0 + step * (-1.0/10)

    // CPU Expert 在每步开始前检查版本
    if (atomic_load(Buffer[r].version) > known_version):
        // 切换到新特征
        known_version = Buffer[r].version
        load_prefix_kv(Buffer[r])   // 加载到 Expert 的 KV cache 槽位

    // Expert 一层层推理
    for layer in range(16):
        if layer is self_attn (even):
            // 1. 从读到的 FeaturePacket 获取 prefix K, V
            // 2. Cat(prefix_KV, self_generated_KV)
            // 3. 做自注意力
        else:
            // layer is cross_attn (odd):
            // 1. 从读到的 FeaturePacket 获取 prefix K, V (VLM 的 K/V)
            // 2. expert.k_proj(VLM_prefix_K) → [1, P, 5, 64]
            // 3. expert.v_proj(VLM_prefix_V) → [1, P, 5, 64]
            // 4. 做注意力 (query=Expert hidden, key/value=VLM projection)

    // 产出 v_t = action_out_proj(suffix_out)
    x_t = x_t + (-1.0/10) * v_t

done → x_t 即为 action chunk [1, 50, 32]
```

### 5.2 两层之间的 KV 差异

```
self_attn 层 (偶数, 0, 2, ..., 14):

    注意力输入 = concat(prefix_KV, suffix_KV)

    key_states 形状 = [1, P + suffix_len, 5, 64]
    value_states 形状 = [1, P + suffix_len, 5, 64]
    query_states 形状 = [1, suffix_len, 15, 64]  (GQA, 15 query heads, 5 KV heads)

    可缓存: 每次去噪步前半部分 (prefix K/V) 不变
            只有 self-attention suffix 部分在增长

cross_attn 层 (奇数, 1, 3, ..., 15):

    注意力输入 = k_proj(prefix_KV) + q_proj(suffix_hidden)

    expert_key_states 形状 = [1, P, 5, 64]  (VLM 的 prefix K 投影到 Expert 空间)
    expert_value_states 形状 = [1, P, 5, 64]
    expert_query_states 形状 = [1, suffix_len, 15, 64]

    完全可缓存: prefix K/V 全程不变
                k_proj(prefix_K) 和 v_proj(prefix_V) 可以一次投影后缓存
```

---

## 6. 协议状态机

### 6.1 GPU 侧状态机

```
           ┌────────────────────────────┐
           │                            ▼
    ┌──────────────┐     ┌──────────────────────┐
    │ IDLE         │     │ VLM_PREFIX_PASS      │
    │ (等待观测)    │────►│ (prefill: 生成 KV)   │
    └──────────────┘     └──────────┬───────────┘
           ▲                        │
           │               ┌────────▼───────────┐
           │               │ PUBLISH_KV          │
           │               │ (写入双缓冲 + 发布   │
           │               │  version)           │
           │               └────────┬───────────┘
           │                        │
           │               ┌────────▼───────────┐
           │               │ SWAP_BUFFER         │
           │               │ (切换写入索引)      │
           └───────────────┴────────────────────┘
```

### 6.2 CPU 侧状态机

```
                            ┌───────────────┐
              ┌─────────────┤ CHECK_VERSION  │
              │             │ (在去噪步边界)  │
              │             └───────┬───────┘
              │                     │
              │          ┌──────────┴──────────┐
              │          ▼                     ▼
              │  ┌──────────────┐    ┌────────────────┐
              │  │ VERSION SAME  │    │ VERSION CHANGED │
              │  │ 继续用旧特征  │    │ 切换到新特征    │
              │  └──────┬───────┘    └───────┬────────┘
              │         │                    │
              │         ▼                    ▼
              │  ┌───────────────────────────────┐
              │  │ DENOISE_STEP (layer 0..15)    │
              │  │   cross_attn: 读 prefix KV    │
              │  │   self_attn:  拼 prefix +新KV │
              │  │   产出 v_t                     │
              │  └───────────────┬───────────────┘
              │                 │
              └─────────────────┘
              (循环 num_steps=10 次)

              完成后: x_t → action chunk [1, 50, 32]
```

### 6.3 首次周期处理

第 1 个控制周期，CPU 没有旧特征可用：

- **策略 A (默认)**: CPU 等待 GPU 完成 prefill → 拿到 version=1 → 才开始去噪
- **策略 B**: CPU 用纯噪声 + 随机 timestep 做一次"空跑"预热，GPU 产出后立即切换
- **策略 C**: CPU 使用上一帧的 KV cache（对第 1 帧不适用，只能用 A 或 B）

**默认选择**: **策略 A**。第 1 周期增加 1 帧 VLM prefill 的等待延迟，之后所有周期双缓冲完全重叠。

---

## 7. 同步与版本控制

### 7.1 原子操作

```c
// GPU 写完后发布 (memory_order_release 保证 buffer 写入在 version 发布前可见)
atomic_store_explicit(&buffer->version, new_version, memory_order_release);

// CPU 在去噪步边界检查 (memory_order_acquire 保证 version 读取后 buffer 内容可见)
uint32_t current_ver = atomic_load_explicit(&buffer->version, memory_order_acquire);
```

### 7.2 版本号规则

| 值 | 含义 |
|----|------|
| 0 | 无效/空 (初始化值) |
| 1, 2, 3, ... | 有效，逐周期递增 |

### 7.3 cycle_id 规则

| 值 | 含义 |
|----|------|
| 0, 1, 2, ... | 与版本号同步递增 |
| `cycle_id - 1` | CPU 可知正在使用的是哪一帧的旧特征 |

### 7.4 同步成本

| 操作 | 估计开销 | 说明 |
|------|---------|------|
| GPU: `atomic_store` | ~50-100 ns | CUDA 全局内存原子操作 |
| CPU: `atomic_load` | ~10-50 ns | 用户态原子读 |
| CPU: KV 加载 (P=141) | ~100-200 μs (预估) | 2.75 MB @ 12-25 GB/s (DDR) |
| CPU: k_proj/v_proj 一次投影 | ~若干 μs | 16 层各一次，可缓存 |

---

## 8. 内存与带宽预算

### 8.1 固定分配大小

| 组件 | 大小 (字节) | 说明 |
|------|------------|------|
| 元数据 (FeaturePacket) | 16 | 4 × uint32 |
| 每层 KV (最大 P=2048) | 2048 × 5 × 64 × 2 × 2 = **2,621,440** | P × heads × head_dim × K+V × sizeof(bf16) |
| 所有层 KV | 16 × 2,621,440 = **41,943,040** | ≈ 41.94 MB |
| **单个 FeaturePacket** | **~41.94 MB** | |
| **双缓冲总计** | **~83.88 MB** | 2 × 41.94 MB |

### 8.2 实际使用大小 (P=141)

| 组件 | 大小 |
|------|------|
| 每层 KV | 141 × 5 × 64 × 2 × 2 = **180,480** bytes ≈ 176 KB |
| 所有层 KV | 16 × 176 KB = **2.75 MB** |
| 单包 + 双缓冲 | 5.5 MB + 元数据 |

### 8.3 Jetson 带宽预算估计

| 场景 | 传输量 | Xavier (137 GB/s) | Orin (204 GB/s) |
|------|--------|-----------------|----------------|
| LIBERO 2cam (P=141) | 2.75 MB | ~20 μs | ~13 μs |
| 最大配置 (P=241) | 4.71 MB | ~34 μs | ~23 μs |

> **注意**: Jetson 是统一内存架构，CPU 和 GPU 共享内存带宽。这些传输不增加总带宽压力——KV 已经在显存中。上面的纯带宽传输时间是理想值，实际需要考虑缓存一致性和原子操作开销。

### 8.4 三种内存分配方案对比

| 方案 | 特性 | 传输用时 | CPU 可见性 | 推荐 |
|------|------|---------|-----------|------|
| **统一内存 (Unified)** | 自动迁移，最省代码 | 同带宽+懒迁移 | ⚠️ 但需预取 (prefetch) | ❌ 懒迁移导致不可预测的延迟 |
| **Page-locked Host Memory** | 固定内存，CPU 直接访问 | ✅ 低复制开销 | ✅ 直接读写 | ✅ **推荐 (M2 默认)** |
| **显式 CUDA Buffer** | cudaMemcpy2D | ❌ 额外复制 | ❌ 需 cudaMemcpy | ❌ 增加延迟和代码复杂度 |

**推荐: Page-locked (pinned) host memory + cudaMemcpyDefault 或 cudaMemcpyDeviceToHost 显式同步。**

理由：
- Jetson 统一内存架构下，pinned memory 和 device memory 物理上是同一片 RAM
- 不需要额外的 PCIe 传输（不是 dGPU）
- 版本号原子操作在 pinned memory 上 CPU/GPU 都能访问

---

## 9. 边界情况处理

### 9.1 CPU 没按时跑完去噪

| 场景 | 处理策略 |
|------|---------|
| CPU 正在跑去噪步 5-9，GPU 已完成新一轮 prefill | CPU 到下一去噪步边界再检查 version，不中断当前步 |
| CPU 去噪耗时 > 控制周期 | 跳过旧特征切换阈值：CPU 用旧特征跑全部 10 步，产生旧动作 |
| CPU 严重延迟 (去噪 > 2 个控制周期) | **回退到串行模式**：GPU 等 CPU 完成后再启动新的 prefill |

**旧特征步数策略**：
```
默认: 去噪步 0-4 用旧特征, 步 5 检查版本切换, 步 5-9 用新特征
可配置: 旧特征步数 = [0, 2, 4, 6, 8, 10] (0=全程等待新特征, 10=全程旧特征)
```

### 9.2 GPU 等待 CPU

如果 CPU 去噪完全在新特征上跑（旧特征步数=0），GPU 可能需要在发布 version 后等待 CPU 读完 buffer[0] 才能覆盖写入。

解决方案：
- 尽量减少覆盖冲突的概率（双缓冲天然解决大部分情况）
- 极端情况下：让 CPU 用更多旧特征步数，GPU 直接写另一个 buffer

### 9.3 第一个控制周期

version=0 表示没有可用特征：
- CPU 检查到 version=0 → 等待 spin 或 sleep
- 或 CPU 执行一次"空跑"去噪（输出丢弃），等 GPU 完成预填充

### 9.4 观测变化导致 P 变化

如果观测序列长度动态变化（如语言指令长度不同，或某些帧缺少图像），`prefix_len` 随之变化：
- CPU 必须读取 `FeaturePacket.prefix_len` 确定实际 P
- self_attn 层的 prefix KV 拼接长度随之变化
- cross_attn 层的 attention mask 宽度也会变化

---

## 10. 附录：验证脚本

### 10.1 GPU 侧生成 KV 测试

```python
# 在 GPU 上执行 VLM prefill 后:
prefix_embs, prefix_pad, prefix_att = model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state)
att_2d = make_att_2d_masks(prefix_pad, prefix_att)
pos = torch.cumsum(prefix_pad, dim=1) - 1

_, past_kv = model.vlm_with_expert.forward(
    attention_mask=att_2d, position_ids=pos,
    past_key_values=None, inputs_embeds=[prefix_embs, None],
    use_cache=True, fill_kv_cache=True,
)

# past_kv = {layer_id: {"key_states": [1, P, 5, 64] bf16,
#                        "value_states": [1, P, 5, 64] bf16}
#           for layer_id in range(16)}

# 写入 FeaturePacket:
for layer_id in range(16):
    k = past_kv[layer_id]["key_states"]   # [1, P, 5, 64] bf16
    v = past_kv[layer_id]["value_states"] # [1, P, 5, 64] bf16
    packet.layers[layer_id].k = k.squeeze(0).contiguous()  # [P, 5, 64]
    packet.layers[layer_id].v = v.squeeze(0).contiguous()  # [P, 5, 64]
```

### 10.2 CPU 侧读取验证

```python
# 在 CPU 上, 从 Buffer 读取后:
packet = load_from_buffer(buffer_read_index)
P = packet.prefix_len

for layer_id in range(16):
    # K: [P, 5, 64] bf16
    k_vlm = packet.layers[layer_id].k[:P]   # 取实际 P
    v_vlm = packet.layers[layer_id].v[:P]   # 取实际 P
    
    if layer_id % 2 == 0:  # self_attn
        # 拼接 prefix_KV 到 Expert 自己生成的 suffix_KV 之前
        pass
    else:  # cross_attn
        # k_proj(k_vlm), v_proj(v_vlm) → cross attention
        pass
```


---

> **版本历史**
>
> | 版本 | 日期 | 修改内容 | 修改人 |
> |------|------|---------|-------|
> | v0.1 | 2026-07-10 | 初始草稿 | [你] |
> | v1.0 | TBD | 双方审阅定稿 | [你]+[搭档] |
