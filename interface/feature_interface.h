/**
 * feature_interface.h — GPU(VLM) ↔ CPU(Expert) 接口契约 (M2 System)
 *
 * ====================================================================
 *  这是 GPU-VLM 侧和 CPU-Expert 侧之间的唯一的接口契约。
 *  一旦定稿，任何修改必须双方同意。
 * ====================================================================
 *
 * 数据流概述 (每个控制周期):
 *   GPU (VLM prefill)
 *     ├─ 生成 prefix KV cache (16 层 × K + V)
 *     ├─ 写入双缓冲区的当前写入缓冲区
 *     ├─ atomic 发布版本号 (version + cycle_id)
 *     └─ 切换写入缓冲区 (ping-pong)
 *
 *   CPU (Action Expert)
 *     ├─ 在 denoising step 边界检查版本号
 *     ├─ 检测到新版本 → 从当前读取缓冲区加载 KV cache
 *     └─ 在去噪过程中使用 prefix KV (交叉注意力 + 前缀自注意力)
 *
 *  每个控制周期:
 *     周期 n: GPU 写入 Buffer[n%2], CPU 读取 Buffer[(n-1)%2]
 *
 * Design Decisions:
 *   - 只传输 VLM prefill 产出的 KV cache.
 *     Expert 在 CPU 上的自注意力 KV (去噪过程中增长) 由 CPU 自行管理, 不跨设备传输.
 *   - 所有 tensor 保持 bf16 (VLM 原生精度).
 *   - Buffer 分配固定最大长度 (MAX_PREFIX_LEN), 支持可变 P.
 *   - atomic 版本号用于无锁同步 (GPU 写完后发布, CPU 在去噪步边界检查).
 */

#ifndef FEATURE_INTERFACE_H_
#define FEATURE_INTERFACE_H_

#include <stdint.h>   // uint32_t, uint64_t
#include <stddef.h>   // size_t
#include <stdbool.h>  // bool

#ifdef __cplusplus
extern "C" {
#endif

// =========================================================================
// 1. 固定模型常量 (SmolVLA-450M / SmolVLM2-500M, attention_mode="cross_attn")
// =========================================================================
// 这些值由模型架构决定, 不变.

#define VLM_NUM_LAYERS         16      // 使用的 VLM transformer 层数 (num_vlm_layers=16)
#define VLM_NUM_KV_HEADS        5      // VLM key-value heads (GQA)
#define VLM_HEAD_DIM           64      // 每个 head 的维度
#define VLM_HIDDEN_SIZE       960      // VLM hidden dimension
#define EXPERT_HIDDEN_SIZE    720      // Action Expert hidden dimension (expert_width_multiplier=0.75)

// KV 量 (每层):
//   K = [1, P, VLM_NUM_KV_HEADS, VLM_HEAD_DIM] = [1, P, 5, 64] bf16
//   V = [1, P, VLM_NUM_KV_HEADS, VLM_HEAD_DIM] = [1, P, 5, 64] bf16

// =========================================================================
// 2. 可变长度参数
// =========================================================================
// P (prefix_length):
//   每次 VLM prefill 的实际 prefix token 数。由图像数量+语言token长度决定。
//   典型值: 2 cameras + 12 lang tokens → P ≈ 141
//   最大值: 3 cameras + 48 lang tokens → P ≈ 241
//   保留值: 2048 (固定分配用安全上限)
#define MAX_PREFIX_LEN       2048    // 固定分配的安全上限 (可容纳最多 ~17 张图像的 token)
#define CHUNK_SIZE             50    // action chunk size (去噪序列长度)

// =========================================================================
// 3. FeaturePacket — 单帧的特征载荷
// =========================================================================
// 语义: VLM prefix 阶段产生的 KV cache, 供 CPU Expert 在去噪过程中做
//       cross-attention (奇数层) 和 self-attention 前缀拼接 (偶数层).
//
// 包含:
//   - 16 层 × K + V, 每层 [1, P, 5, 64] bf16
//   - 元数据: 版本号, 控制周期 ID, 实际 prefix 长度

// 每层 KV 缓存大小 (最大分配)
#define KV_PER_LAYER_SIZE  (MAX_PREFIX_LEN * VLM_NUM_KV_HEADS * VLM_HEAD_DIM)

// bf16 类型 (2 字节)
typedef uint16_t bf16;

/**
 * 单层的 KV cache 条目.
 *
 * 内存布局: 连续存储 K 和 V, 各为 [P, num_kv_heads, head_dim]
 * Row-major: K[idx] = k[p * num_kv_heads * head_dim + h * head_dim + d]
 *
 * CPU Expert access pattern:
 *   self_attn 层 (偶数, 0,2,4,...,14):
 *     concat(prefix_KV, suffix_KV) → softmax → weighted sum
 *   cross_attn 层 (奇数, 1,3,5,...,15):
 *     expert_k_proj(reshape(prefix_K)) , expert_v_proj(reshape(prefix_V))
 */
typedef struct {
    bf16 k[KV_PER_LAYER_SIZE];  // [P, 5, 64] bf16 — VLM prefix key states
    bf16 v[KV_PER_LAYER_SIZE];  // [P, 5, 64] bf16 — VLM prefix value states
} LayerKV;

// 每个控制周期的完整特征包
#define MAX_CONTROL_CYCLES  UINT32_MAX

typedef struct {
    // === 元数据 (版本控制) ===
    uint32_t version;        // 原子递增版本号, GPU 写入后发布
                             //   - GPU: fill_kv_cache 完成后 version++
                             //   - CPU: 在去噪步边界检查, 检测到更新则切换特征
                             //   - 初始值: 0 (表示无效/空), 第一帧从 1 开始
    uint32_t cycle_id;       // 控制周期序号 (0, 1, 2, ...)
                             //   - 用于追踪: 这个特征对应第几帧观测
                             //   - CPU 可通过 (cycle_id - 1) 得知用了哪一帧的旧特征
    uint32_t prefix_len;     // 实际的 prefix token 数 (P_actual, <= MAX_PREFIX_LEN)
                             //   - 变长关键参数, CPU 必须使用此值而非 MAX_PREFIX_LEN
                             //   - 无效/空时为 0
    uint32_t padding;        // 对齐填充 (64-bit 对齐 reserved字段)

    // === KV Cache 载荷 ===
    // 共 VLM_NUM_LAYERS (16) 层, 每层含 K 和 V
    // 索引规则: layers[layer_id] → layer_id = 0..15
    //   偶数层 (0,2,4,...,14): Expert self_attn (VLM prefix KV 拼接到序列开头)
    //   奇数层 (1,3,5,...,15): Expert cross_attn (VLM prefix KV 作为 attention target)
    LayerKV layers[VLM_NUM_LAYERS];

} FeaturePacket;

// FeaturePacket 总大小 (bytes)
//   元数据: 4 × uint32_t = 16 bytes (加上填充 → 16 bytes)
//   载荷: 16 × 2 × MAX_PREFIX_LEN × 5 × 64 × sizeof(bf16)
//       = 16 × 2 × 2048 × 5 × 64 × 2 = 41,943,040 bytes ≈ 41.94 MB
//   总计: ≈ 41.94 MB

// =========================================================================
// 4. 双缓冲协议
// =========================================================================

// 双缓冲区数
#define NUM_BUFFERS  2

/**
 * 双缓冲状态结构.
 *
 * GPU 和 CPU 共享此结构, 通过 version 原子变量进行无锁同步.
 *
 * 协议:
 *   ┌─────────────────────────────────────────────────────────────────┐
 *   │  周期n: GPU 写入 buffer[write_idx], CPU 读取 buffer[read_idx]  │
 *   │  周期n+1: 交换角色 (ping-pong)                                  │
 *   │                                                                │
 *   │  GPU:                                                          │
 *   │    1. 获取 write_idx (当前写入缓冲区)                           │
 *   │    2. 填充 buffer[write_idx] (KV cache + 元数据)               │
 *   │    3. atomic_store(version, new_version)  // memory_order_release│
 *   │    4. 交换 write_idx = 1 - write_idx                           │
 *   │                                                                │
 *   │  CPU:                                                          │
 *   │    1. 在去噪步边界: atomic_load(read_idx's version)            │
 *   │    2. 若 version 更新: 切换 read_idx 并加载新特征              │
 *   │    3. 用旧特征跑早期去噪步, 切到新特征后跑后期步               │
 *   └─────────────────────────────────────────────────────────────────┘
 */
typedef struct {
    // 两个缓冲区 (ping-pong)
    FeaturePacket buffers[NUM_BUFFERS];

    // 当前 GPU 写入索引 (0 或 1)
    // GPU 在每次写完一个控制周期后切换此值
    volatile int32_t current_write_idx;

    // 保留 / 对齐
    int32_t reserved[3];

} DoubleBuffer;

// =========================================================================
// 5. 辅助常量与内联函数
// =========================================================================

// 状态指示
#define FEATURE_INVALID     0   // version=0 表示无效包
#define FEATURE_VALID       1   // version>0 表示有效

/**
 * 获取一层的 KV 总字节数 (实际 P, 非最大分配).
 *
 * @param prefix_len  实际 prefix 长度 (来自 FeaturePacket.prefix_len)
 * @return  该层 K 和 V 的总字节数
 */
static inline size_t layer_kv_byte_size(uint32_t prefix_len) {
    return (size_t)prefix_len * VLM_NUM_KV_HEADS * VLM_HEAD_DIM * sizeof(bf16) * 2;
}

/**
 * 获取整个 Packet 的 KV 总字节数 (实际 P, 非最大分配).
 *
 * @param prefix_len  实际 prefix 长度
 * @return  所有层 K+V 总字节数 (不含元数据)
 */
static inline size_t packet_kv_byte_size(uint32_t prefix_len) {
    return layer_kv_byte_size(prefix_len) * VLM_NUM_LAYERS;
}

/**
 * 检查 FeaturePacket 是否有效.
 *
 * @param pkt  FeaturePacket 指针
 * @return     true 有效, false 无效
 */
static inline bool is_feature_valid(const FeaturePacket* pkt) {
    return pkt->version > 0 && pkt->prefix_len > 0 && pkt->prefix_len <= MAX_PREFIX_LEN;
}

/**
 * 检查当前 buffer 的 feature 是否在一个控制周期内有效.
 * 如果 version 未变, 说明 GPU 尚未产生新特征, CPU 继续使用旧特征.
 *
 * @param buffer         FeaturePacket 指针
 * @param known_version  CPU 已知的最新版本号
 * @return               true 特征有效且未被更新
 */
static inline bool is_feature_current(const FeaturePacket* buffer, uint32_t known_version) {
    return buffer->version == known_version;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // FEATURE_INTERFACE_H_
