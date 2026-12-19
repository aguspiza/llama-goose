// The Vulkan backend's shader variants, listed in C++ by llama.cpp's
// vulkan-shaders-gen (gen/, scripts/fetch-vulkan.sh). Their GLSL sources are
// in ggml-vulkan-shaderc's library (vulkan_shaderc.cpp).
#if __has_include("ggml-vulkan-shaders.hpp")
#include "gen/defines.h"
#include "ggml-vulkan-shader-variants.cpp"
#endif
