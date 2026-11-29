// ggml's registry of backends (ggml-backend-reg.cpp), with the Vulkan one
// when it is built (gen/ holds its shaders: scripts/fetch-vulkan.sh), as
// llama.cpp's build defines GGML_USE_VULKAN for it.
#if __has_include("ggml-vulkan-shaders.hpp")
#define GGML_USE_VULKAN
#endif
#include "../../ggml/src/ggml-backend-reg.cpp"
