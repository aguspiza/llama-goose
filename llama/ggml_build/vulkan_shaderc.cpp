// ggml-vulkan compiles its shaders with Shaderc when it opens a device,
// through ggml_vk_compile_shader_variant. That function and the shaders'
// sources are in the library ggml-vulkan's CMake builds with
// GGML_VULKAN_SHADERC_SHARED (gen/lib, scripts/fetch-vulkan.sh), which ships
// beside the programs: taken from it when first called, as vulkan_loader.cpp
// takes the Vulkan loader's functions (decisions/0017).
#if __has_include("ggml-vulkan-shaders.hpp")
#include "../../ggml/src/ggml-vulkan/ggml-vulkan-shaderc.h"
#include <cstdio>
#include <cstdlib>
#ifdef _WIN32
#include <windows.h>
static void * lg_shaderc_sym(const char * name) {
    static HMODULE lib = LoadLibraryA("ggml-vulkan-shaderc.dll");
    return lib ? (void *) GetProcAddress(lib, name) : nullptr;
}
#else
#include <dlfcn.h>
static void * lg_shaderc_sym(const char * name) {
    static void * lib = dlopen("libggml-vulkan-shaderc.so", RTLD_NOW | RTLD_LOCAL);
    return lib ? dlsym(lib, name) : nullptr;
}
#endif

extern "C" void ggml_vk_compile_shader_variant(size_t size, const char * data, const char * epilogue,
        size_t epilogue_size, size_t n_slots, void (*receive)(void *, const uint32_t *, size_t, const char *), void * user) {
    using fn_t = void (*)(size_t, const char *, const char *, size_t, size_t,
                          void (*)(void *, const uint32_t *, size_t, const char *), void *);
    static auto f = (fn_t) lg_shaderc_sym("ggml_vk_compile_shader_variant");
    if (!f) {
        fprintf(stderr, "ggml-vulkan-shaderc: the library that compiles the Vulkan shaders is not beside the program\n");
        abort();
    }
    f(size, data, epilogue, epilogue_size, n_slots, receive, user);
}
#endif
