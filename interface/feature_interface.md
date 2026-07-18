# GPU-VLM / CPU-Expert 唯一接口契约

## 1. 契约范围

GPU-VLM 是唯一生产者，CPU-Expert 是唯一消费者。双方只通过两个预先分配的 payload
buffer 和 `FeaturePacket` 元数据耦合。任何 shape、dtype、layout、语义或版本规则的修改，
必须由两侧共同评审后更新本文档和测试。

该接口是同一进程内的 C++ source-level contract，不承诺跨编译器的二进制 ABI。若未来改成
跨进程通信，应单独定义稳定序列化格式，不能直接传输包含 `std::string` / `std::vector` 的对象。

## 2. FeaturePacket 语义

| 字段 | 约束 |
|---|---|
| `tensor.data` | 指向预分配 slot；publish 后、ReadLease 释放前地址不变 |
| `tensor.bytes` | 当前有效 payload 字节数，不得超过 slot capacity |
| `name` | 冻结逻辑名 `prefix_kv` |
| `semantic` | 人类可读语义，不用于运行时分支 |
| `shape` | 各维必须为正，必须与 `tensor.shape` 一致 |
| `type` | 必须与 `tensor.dtype` 一致 |
| `layout` | contiguous 或显式 strided；stride 单位是 element |
| `version` | buffer 内严格单调递增，从 1 开始，由 publish 自动生成 |
| `cycle_id` | 该 payload 对应的控制周期，非负 |
| `prefix_length` | 实际 prefix 长度 `P`，范围 `[1,2048]` |
| `valid_until` | inclusive control-cycle id；`-1` 表示不设过期时间 |

当前 SmolVLA-450M 的技术口径固定为 **只跨侧传输 VLM prefix KV cache**，不传
conditioning hidden states 或 suffix embeddings。该口径与 GPU-VLM 侧 v1.0 契约对齐：

- 16 层，每层 K 和 V 各一个 tensor；
- 每个 K/V 的有效逻辑 shape 为 `[B, P, 5, 64]`，当前正式协议 `B=1`；
- `P` 是运行时 prefix 长度；实测 `P=177`，固定容量上限为 2048；
- dtype 为 BF16；slot 的固定存储 shape 为 `[16,2,2048,5,64]`，采用 layer-major、每层 K 后 V；
- 每个 K/V 均按 `MAX_PREFIX_LEN=2048` 预留，实际长度由 `prefix_length` 指定，层间偏移不得按实际 `P` 压紧；
- `P=177` 时 16 层 K/V payload 为 3,624,960 bytes（不含元数据）。

每个 slot 的固定 payload capacity 为 41,943,040 bytes；上面的 3,624,960 bytes 是有效数据量，
不是下一层 K/V 的存储偏移，也不是 publish 时可缩小的固定槽跨度。

prefix padding mask、observation state `[B,6]`、noisy action `[B,50,32]` 和 timestep `[B]`
由 CPU-Expert 调用侧持有。`state_proj`、`action_in_proj`、两个 timestep MLP 和
`action_out_proj` 均在 CPU 侧执行；它们不能被解释为已包含在只传 KV 的 payload 中。
Expert 输出 velocity `[B,50,32]`，最终 action chunk 只消费前 7 个动作维度。

技术 schema 已与 `VLA_accelerated_inference-master/interface/feature_interface.md` v1.0 对齐；
负责人姓名和签字仍属于行政冻结项，未签字前不得写成双方正式验收完成。

## 3. 双缓冲协议

1. 初始化阶段分配 slot A/B。生产运行期间不得改变地址或容量。
2. GPU 生产者调用 `try_begin_write()` 获取当前非 published slot。
3. GPU 将 tensor 写入 `WriteLease::data()` 指向的内存。
4. GPU 写入是异步时，生产者必须先等待对应 CUDA event/stream 完成。
5. 生产者调用 `publish()`；元数据先写入，随后以 release store 发布 `(version, slot)`。
6. CPU 只在 denoising step 边界调用 `try_acquire(last_seen_version, cycle)`。
7. CPU 以 acquire load 观察新版本；若版本未更新或 packet 已过期，返回空。
8. `ReadLease` 存活期间 slot 不会被复用。CPU 切换到新 packet 后应释放旧 lease。
9. 如果 inactive slot 仍被 CPU 持有，`try_begin_write()` 返回空，GPU 不得覆盖它。

atomic release/acquire 只保证 CPU 元数据及 host/unified-memory 写入的可见性，不能代替 CUDA
stream/event 同步。

## 4. Jetson 内存约定

`FeatureDoubleBuffer` 不负责 payload 分配。Jetson 合流时应由系统侧使用 `cudaMallocManaged`
或经过验证的 mapped pinned memory 分配两块固定内存，再以 `BufferSlot` 注入。CPU-Expert 只
接受 `Host` 或 `Unified` memory；`DeviceOnly` packet 不可直接解引用。

## 5. stale 与版本策略

- CPU 在每个 denoising step 结束后记录已消费 `version`。
- 新版本不存在时，可继续使用当前 lease，但必须满足 `current_cycle <= valid_until`。
- 当前 packet 过期且无新版本时，调用方必须进入显式 fallback/error，不得静默使用过期特征。
- version 只表达发布顺序；control cycle 使用 `valid_until` 表达，两者不能混用。

## 6. 冻结与验收

接口冻结前双方共同确认：

- Feature 名称、语义、shape、dtype、stride/layout；
- 分配方式和每个 slot capacity；
- CUDA 写完成到 host publish 的同步点；
- control cycle 与 `valid_until` 的定义；
- stale fallback；
- 版本计数和日志字段。

验收测试至少覆盖正常发布、无新版本、过期 packet、读者阻止 slot 复用、放弃写入释放锁、
容量越界，以及 deterministic synthetic tensor。

当前冻结状态：KV-only 技术口径、shape、dtype、布局、容量和 step-boundary 切换点已确定；
Jetson 上采用 managed memory 还是 mapped pinned memory、CUDA event 的具体所有者以及负责人具名签字
仍需在目标设备联调时填写。上述未决项不得通过静默默认值进入正式 runtime。
