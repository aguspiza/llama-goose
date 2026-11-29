// The few Vulkan functions ggml's Vulkan backend calls by name rather than
// through Vulkan-Hpp's dynamic dispatcher, taken from the Vulkan loader
// (vulkan-1.dll, libvulkan.so.1) when first called: the programs link no
// Vulkan library, and start where there is none (then no device is found).
#if __has_include("ggml-vulkan-shaders.hpp")
#include <vulkan/vulkan_core.h>
#ifdef _WIN32
#include <windows.h>
static void * lg_vk_sym(const char * name) {
    static HMODULE lib = LoadLibraryA("vulkan-1.dll");
    return lib ? (void *) GetProcAddress(lib, name) : nullptr;
}
#else
#include <dlfcn.h>
static void * lg_vk_sym(const char * name) {
    static void * lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    return lib ? dlsym(lib, name) : nullptr;
}
#endif

extern "C" {

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char * name) {
    static auto f = (PFN_vkGetInstanceProcAddr) lg_vk_sym("vkGetInstanceProcAddr");
    return f ? f(instance, name) : nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char * name) {
    static auto f = (PFN_vkGetDeviceProcAddr) lg_vk_sym("vkGetDeviceProcAddr");
    return f ? f(device, name) : nullptr;
}

VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(VkPhysicalDevice device, VkPhysicalDeviceFeatures2 * features) {
    static auto f = (PFN_vkGetPhysicalDeviceFeatures2) lg_vk_sym("vkGetPhysicalDeviceFeatures2");
    f(device, features);
}

VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, uint32_t n, const VkBufferCopy * regions) {
    static auto f = (PFN_vkCmdCopyBuffer) lg_vk_sym("vkCmdCopyBuffer");
    f(cmd, src, dst, n, regions);
}

}
#endif
