// ggml's Vulkan backend: src/ggml-vulkan/ggml-vulkan-buffers.cpp, when gen/ holds its
// shaders (scripts/fetch-vulkan.sh) and the defines they were compiled with.
#if __has_include("ggml-vulkan-shaders.hpp")
#include "gen/defines.h"
#include "../../ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp"
#endif
