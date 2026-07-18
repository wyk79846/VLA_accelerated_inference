#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vla_quant::feature {

inline constexpr std::int64_t kVlmNumLayers = 16;
inline constexpr std::int64_t kVlmNumKvHeads = 5;
inline constexpr std::int64_t kVlmHeadDim = 64;
inline constexpr std::int64_t kMaxPrefixLength = 2048;
inline constexpr std::int64_t kActionChunkSize = 50;
inline constexpr std::int64_t kActionDimension = 32;

enum class DType : std::uint8_t {
    Float16,
    BFloat16,
    Float32,
    Int8,
    UInt8,
    Int32,
    Int64,
    Bool,
};

enum class Layout : std::uint8_t {
    Contiguous,
    Strided,
};

enum class MemorySpace : std::uint8_t {
    Host,
    Unified,
    DeviceOnly,
};

struct TensorView {
    void* data = nullptr;
    std::size_t bytes = 0;
    std::vector<std::int64_t> shape;
    std::vector<std::int64_t> strides;
    DType dtype = DType::Float16;
    Layout layout = Layout::Contiguous;
    MemorySpace memory_space = MemorySpace::Host;
};

struct FeaturePacket {
    TensorView tensor;
    std::string name;
    std::string semantic;
    std::vector<std::int64_t> shape;
    DType type = DType::Float16;
    Layout layout = Layout::Contiguous;
    std::int64_t version = 0;
    std::int64_t cycle_id = 0;
    std::int64_t prefix_length = 0;
    std::int64_t valid_until = -1;
};

struct FeatureDescriptor {
    std::string name;
    std::string semantic;
    std::vector<std::int64_t> shape;
    std::vector<std::int64_t> strides;
    DType type = DType::Float16;
    Layout layout = Layout::Contiguous;
    MemorySpace memory_space = MemorySpace::Host;
    std::int64_t cycle_id = 0;
    std::int64_t prefix_length = 0;
    std::int64_t valid_until = -1;
};

struct BufferSlot {
    std::byte* data = nullptr;
    std::size_t capacity = 0;
};

std::size_t dtype_size(DType dtype);
std::size_t element_count(const std::vector<std::int64_t>& shape);
std::size_t required_bytes(const std::vector<std::int64_t>& shape, DType dtype);
std::size_t required_storage_bytes(
    const std::vector<std::int64_t>& shape,
    const std::vector<std::int64_t>& strides,
    DType dtype
);
std::vector<std::int64_t> contiguous_strides(const std::vector<std::int64_t>& shape);
std::vector<std::int64_t> prefix_kv_storage_shape();
std::size_t prefix_kv_payload_bytes();
std::size_t prefix_kv_valid_bytes(std::int64_t prefix_length);
FeatureDescriptor prefix_kv_descriptor(
    std::int64_t cycle_id,
    std::int64_t prefix_length,
    MemorySpace memory_space,
    std::int64_t valid_until = -1
);
bool is_cpu_accessible(MemorySpace memory_space) noexcept;
void validate_feature_packet(const FeaturePacket& packet);

class FeatureDoubleBuffer {
public:
    class WriteLease {
    public:
        WriteLease() noexcept = default;
        WriteLease(const WriteLease&) = delete;
        WriteLease& operator=(const WriteLease&) = delete;
        WriteLease(WriteLease&& other) noexcept;
        WriteLease& operator=(WriteLease&& other) noexcept;
        ~WriteLease();

        std::byte* data() const noexcept;
        std::size_t capacity() const noexcept;
        std::size_t slot_index() const noexcept;
        explicit operator bool() const noexcept;

    private:
        friend class FeatureDoubleBuffer;
        WriteLease(FeatureDoubleBuffer* owner, std::size_t slot_index) noexcept;
        void release_without_publish() noexcept;

        FeatureDoubleBuffer* owner_ = nullptr;
        std::size_t slot_index_ = 0;
    };

    class ReadLease {
    public:
        ReadLease() noexcept = default;
        ReadLease(const ReadLease&) = delete;
        ReadLease& operator=(const ReadLease&) = delete;
        ReadLease(ReadLease&& other) noexcept;
        ReadLease& operator=(ReadLease&& other) noexcept;
        ~ReadLease();

        const FeaturePacket& packet() const;
        const FeaturePacket* operator->() const;
        const FeaturePacket& operator*() const;
        std::size_t slot_index() const noexcept;
        explicit operator bool() const noexcept;

    private:
        friend class FeatureDoubleBuffer;
        ReadLease(FeatureDoubleBuffer* owner, std::size_t slot_index) noexcept;
        void release() noexcept;

        FeatureDoubleBuffer* owner_ = nullptr;
        std::size_t slot_index_ = 0;
    };

    FeatureDoubleBuffer(BufferSlot slot_a, BufferSlot slot_b);
    FeatureDoubleBuffer(const FeatureDoubleBuffer&) = delete;
    FeatureDoubleBuffer& operator=(const FeatureDoubleBuffer&) = delete;

    std::optional<WriteLease> try_begin_write() noexcept;
    std::int64_t publish(
        WriteLease&& lease,
        FeatureDescriptor descriptor,
        std::size_t bytes_used
    );

    std::optional<ReadLease> try_acquire(
        std::int64_t last_seen_version,
        std::int64_t current_control_cycle
    ) noexcept;

    std::int64_t latest_version() const noexcept;
    std::size_t slot_capacity(std::size_t slot_index) const;

private:
    struct SlotState {
        BufferSlot storage;
        FeaturePacket packet;
        std::atomic<std::uint32_t> readers{0};
    };

    static std::uint64_t pack_token(std::int64_t version, std::size_t slot_index);
    static std::int64_t token_version(std::uint64_t token) noexcept;
    static std::size_t token_slot(std::uint64_t token) noexcept;
    void cancel_write(std::size_t slot_index) noexcept;
    void release_reader(std::size_t slot_index) noexcept;

    std::array<SlotState, 2> slots_;
    std::atomic<std::uint64_t> published_token_{0};
    std::atomic<bool> writer_active_{false};
    std::int64_t next_version_ = 1;
};

class OwnedFeatureDoubleBuffer {
public:
    explicit OwnedFeatureDoubleBuffer(std::size_t bytes_per_slot);

    FeatureDoubleBuffer& buffer() noexcept;
    const FeatureDoubleBuffer& buffer() const noexcept;

private:
    std::array<std::vector<std::byte>, 2> storage_;
    FeatureDoubleBuffer buffer_;
};

}  // namespace vla_quant::feature
