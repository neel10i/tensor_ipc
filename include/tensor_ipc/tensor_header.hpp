#pragma once

#include <cstdint>
#include <cstring>
#include <string>

namespace tensor_ipc {

/**
 * TensorHeader: Simple, robust metadata for any tensor
 * 
 * This struct contains all the information needed to reconstruct
 * a tensor from raw data in shared memory.
 */
struct TensorHeader {
    // Validation fields
    uint32_t magic;           // 0xDEADBEEF for format validation
    uint32_t version;         // Protocol version (future compatibility)
    
    // Tensor metadata
    uint32_t ndim;            // Number of dimensions (0-8)
    uint32_t dtype;           // Data type (see DType enum below)
    uint64_t shape[8];        // Tensor dimensions (max 8D)
    uint64_t strides[8];      // Memory layout (for non-contiguous arrays)
    uint64_t data_size;       // Total bytes of tensor data
    
    // Basic flags and debugging
    uint32_t flags;           // Memory layout flags (see Flags enum below)
    char name[32];            // Optional tensor name for debugging
    
    // Constructor
    TensorHeader();
    
    // Validation
    bool is_valid() const;
    void set_name(const std::string& tensor_name);
    std::string get_name() const;
    
    // Helper to calculate total size needed (header + data)
    size_t total_size() const;
};

// Magic number for format validation
constexpr uint32_t TENSOR_IPC_MAGIC = 0xDEADBEEF;
constexpr uint32_t TENSOR_IPC_VERSION = 1;

// Data types (matches common NumPy dtypes)
enum class DType : uint32_t {
    FLOAT32 = 0,
    FLOAT64 = 1,
    INT32 = 2,
    INT64 = 3,
    UINT32 = 4,
    UINT64 = 5,
    BOOL = 6,
    INT8 = 7,
    UINT8 = 8,
    INT16 = 9,
    UINT16 = 10
};

// Memory layout flags
enum class Flags : uint32_t {
    CONTIGUOUS = 1 << 0,      // Data is contiguous in memory
    C_ORDER = 1 << 1,         // C-style (row-major) ordering
    FORTRAN_ORDER = 1 << 2,   // Fortran-style (column-major) ordering
    WRITABLE = 1 << 3         // Data can be modified
};

// Helper functions
const char* dtype_name(DType dtype);
size_t dtype_size(DType dtype);

} // namespace tensor_ipc 