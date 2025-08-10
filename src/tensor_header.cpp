#include "tensor_ipc/tensor_header.hpp"
#include <algorithm>

namespace tensor_ipc {

// Constructor - initialize with safe defaults
TensorHeader::TensorHeader() {
    magic = TENSOR_IPC_MAGIC;
    version = TENSOR_IPC_VERSION;
    ndim = 0;
    dtype = static_cast<uint32_t>(DType::FLOAT32);
    data_size = 0;
    flags = 0;
    
    // Zero out arrays
    std::fill(shape, shape + 8, 0);
    std::fill(strides, strides + 8, 0);
    std::memset(name, 0, sizeof(name));
}

// Validate the header
bool TensorHeader::is_valid() const {
    // Check magic number
    if (magic != TENSOR_IPC_MAGIC) {
        return false;
    }
    
    // Check version compatibility (for now, only version 1)
    if (version != TENSOR_IPC_VERSION) {
        return false;
    }
    
    // Check dimensions are reasonable
    if (ndim > 8) {
        return false;
    }
    
    // Check that shape makes sense for the given ndim
    for (uint32_t i = 0; i < ndim; i++) {
        if (shape[i] == 0) {
            return false; // No zero dimensions allowed
        }
    }
    
    // Check data type is valid
    if (dtype > static_cast<uint32_t>(DType::UINT16)) {
        return false;
    }
    
    return true;
}

// Set tensor name (with bounds checking)
void TensorHeader::set_name(const std::string& tensor_name) {
    std::strncpy(name, tensor_name.c_str(), sizeof(name) - 1);
    name[sizeof(name) - 1] = '\0'; // Ensure null termination
}

// Get tensor name as string
std::string TensorHeader::get_name() const {
    return std::string(name);
}

// Calculate total size needed (header + data)
size_t TensorHeader::total_size() const {
    return sizeof(TensorHeader) + data_size;
}

// Helper function: get human-readable dtype name
const char* dtype_name(DType dtype) {
    switch (dtype) {
        case DType::FLOAT32: return "float32";
        case DType::FLOAT64: return "float64";
        case DType::INT32: return "int32";
        case DType::INT64: return "int64";
        case DType::UINT32: return "uint32";
        case DType::UINT64: return "uint64";
        case DType::BOOL: return "bool";
        case DType::INT8: return "int8";
        case DType::UINT8: return "uint8";
        case DType::INT16: return "int16";
        case DType::UINT16: return "uint16";
        default: return "unknown";
    }
}

// Helper function: get dtype size in bytes
size_t dtype_size(DType dtype) {
    switch (dtype) {
        case DType::FLOAT32: return 4;
        case DType::FLOAT64: return 8;
        case DType::INT32: return 4;
        case DType::INT64: return 8;
        case DType::UINT32: return 4;
        case DType::UINT64: return 8;
        case DType::BOOL: return 1;
        case DType::INT8: return 1;
        case DType::UINT8: return 1;
        case DType::INT16: return 2;
        case DType::UINT16: return 2;
        default: return 0;
    }
}

} // namespace tensor_ipc 