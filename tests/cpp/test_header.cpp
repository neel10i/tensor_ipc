#include <catch2/catch_test_macros.hpp>
#include "tensor_ipc/tensor_header.hpp"

using namespace tensor_ipc;

TEST_CASE("TensorHeader basic construction", "[tensor_header]") {
    TensorHeader header;
    
    SECTION("Default constructor sets correct values") {
        REQUIRE((header.magic == TENSOR_IPC_MAGIC));
        REQUIRE((header.version == TENSOR_IPC_VERSION));
        REQUIRE((header.ndim == 0u));
        REQUIRE((header.dtype == static_cast<uint32_t>(DType::FLOAT32)));
        REQUIRE((header.data_size == 0u));
        REQUIRE((header.flags == 0u));
    }
    
    SECTION("Header is valid after default construction") {
        REQUIRE(header.is_valid());
    }
}

TEST_CASE("TensorHeader validation", "[tensor_header]") {
    TensorHeader header;
    
    SECTION("Valid header passes validation") {
        header.ndim = 2;
        header.shape[0] = 100;
        header.shape[1] = 200;
        header.dtype = static_cast<uint32_t>(DType::FLOAT32);
        header.data_size = 100 * 200 * 4; // 100x200 float32
        
        REQUIRE(header.is_valid());
    }
    
    SECTION("Invalid magic number fails validation") {
        header.magic = 0x12345678;
        REQUIRE_FALSE(header.is_valid());
    }
    
    SECTION("Invalid version fails validation") {
        header.version = 99;
        REQUIRE_FALSE(header.is_valid());
    }
    
    SECTION("Too many dimensions fails validation") {
        header.ndim = 10; // Max is 8
        REQUIRE_FALSE(header.is_valid());
    }
    
    SECTION("Zero dimension fails validation") {
        header.ndim = 2;
        header.shape[0] = 100;
        header.shape[1] = 0; // Invalid: zero dimension
        REQUIRE_FALSE(header.is_valid());
    }
    
    SECTION("Invalid dtype fails validation") {
        header.dtype = 999; // Invalid dtype
        REQUIRE_FALSE(header.is_valid());
    }
}

TEST_CASE("TensorHeader name handling", "[tensor_header]") {
    TensorHeader header;
    
    SECTION("Set and get short name") {
        header.set_name("test");
        REQUIRE((header.get_name() == "test"));
    }
    
    SECTION("Set and get long name (truncation)") {
        std::string long_name = "this_is_a_very_long_tensor_name_that_exceeds_the_limit";
        header.set_name(long_name);
        
        std::string retrieved = header.get_name();
        REQUIRE((retrieved.length() < long_name.length()));
        REQUIRE((retrieved.length() <= 31u)); // Max 31 chars + null terminator
    }
    
    SECTION("Empty name handling") {
        header.set_name("");
        REQUIRE((header.get_name() == ""));
    }
}

TEST_CASE("TensorHeader size calculation", "[tensor_header]") {
    TensorHeader header;
    
    SECTION("Total size includes header and data") {
        header.data_size = 1000;
        size_t expected = sizeof(TensorHeader) + 1000;
        REQUIRE((header.total_size() == expected));
    }
    
    SECTION("Zero data size") {
        header.data_size = 0;
        REQUIRE((header.total_size() == sizeof(TensorHeader)));
    }
}

TEST_CASE("DType helper functions", "[tensor_header]") {
    SECTION("dtype_name returns correct strings") {
        REQUIRE((std::string(dtype_name(DType::FLOAT32)) == "float32"));
        REQUIRE((std::string(dtype_name(DType::FLOAT64)) == "float64"));
        REQUIRE((std::string(dtype_name(DType::INT32)) == "int32"));
        REQUIRE((std::string(dtype_name(DType::BOOL)) == "bool"));
    }
    
    SECTION("dtype_size returns correct sizes") {
        REQUIRE((dtype_size(DType::FLOAT32) == 4u));
        REQUIRE((dtype_size(DType::FLOAT64) == 8u));
        REQUIRE((dtype_size(DType::INT32) == 4u));
        REQUIRE((dtype_size(DType::INT64) == 8u));
        REQUIRE((dtype_size(DType::BOOL) == 1u));
        REQUIRE((dtype_size(DType::INT8) == 1u));
        REQUIRE((dtype_size(DType::INT16) == 2u));
    }
}

TEST_CASE("Real-world tensor examples", "[tensor_header]") {
    SECTION("2D float32 matrix (like NumPy array)") {
        TensorHeader header;
        header.ndim = 2;
        header.shape[0] = 256;
        header.shape[1] = 256;
        header.dtype = static_cast<uint32_t>(DType::FLOAT32);
        header.data_size = 256 * 256 * 4;
        header.flags = static_cast<uint32_t>(Flags::CONTIGUOUS) | 
                       static_cast<uint32_t>(Flags::C_ORDER);
        header.set_name("image_tensor");
        
        REQUIRE(header.is_valid());
        REQUIRE((header.get_name() == "image_tensor"));
        
        size_t expected_size = sizeof(TensorHeader) + (256 * 256 * 4);
        REQUIRE((header.total_size() == expected_size));
    }
    
    SECTION("1D int64 vector") {
        TensorHeader header;
        header.ndim = 1;
        header.shape[0] = 1000;
        header.dtype = static_cast<uint32_t>(DType::INT64);
        header.data_size = 1000 * 8;
        header.set_name("indices");
        
        REQUIRE(header.is_valid());
        
        size_t expected_size = sizeof(TensorHeader) + 8000;
        REQUIRE((header.total_size() == expected_size));
    }
} 