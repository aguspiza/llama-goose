# ADR 0017 — ggml-vulkan's Shaderc as a library the programs load at run time

- **Date:** 2026-12-19
- **Status:** accepted

## Context

Until llama.cpp 8f3abefc7, ggml-vulkan's shaders were compiled to SPIR-V
at build time (glslc, through vulkan-shaders-gen) and embedded in C++.
`.github/workflows/vulkan.yml` built them and `scripts/fetch-vulkan.sh` put
the generated sources in `llama/ggml_build/gen`, where the wrappers of
`ggml/cpu/ggml_cpu.build` compile them in.

Now ggml-vulkan embeds the GLSL sources and compiles each shader variant
when a device is opened, with Shaderc (glslang and SPIRV-Tools). Its CMake
downloads and builds Shaderc, and links it into ggml-vulkan as a static
archive, or, with `GGML_VULKAN_SHADERC_SHARED`, builds it into a shared
library of its own, `ggml-vulkan-shaderc`, that exports one function:
`ggml_vk_compile_shader_variant`.

A `.build` file names system libraries only (`c_libs`, `-l<name>`): it has
no library path, and no way to link an archive that exists only when
`gen/` was downloaded. The programs without `gen/` must still build and
run on the CPU alone.

## Decision

vulkan.yml builds the reference with `GGML_VULKAN_SHADERC_SHARED=ON`, and
ships `ggml-vulkan-shaderc.dll` with the reference programs and in the
`ggml-vulkan-gen` artifact. The port defines
`ggml_vk_compile_shader_variant` in a wrapper of its own
(`llama/ggml_build/vulkan_shaderc.cpp`), which opens the library beside the
program on first use and calls its function, as `vulkan_loader.cpp` does
for the Vulkan loader. The library is the same code built by the same gcc
as the reference's, so a shader compiles to the same SPIR-V on both sides.

## Discarded

- **The static archive (`libshaderc_combined.a`) linked in:** a `.build`
  cannot reach it (no library path, nor a link conditional on `gen/`).
  `scripts/build.sh` could add it to the link it runs, but a plain
  `goose build` would then fail to link whenever `gen/` is there.
- **Building Shaderc's sources in a `.build`:** glslang and SPIRV-Tools are
  hundreds of thousands of lines that llama.cpp downloads at configure time
  and does not keep; the port would have to vendor them outside `ggml/`.
- **The reference with static Shaderc and the library built apart:** two
  Shaderc builds to keep alike for nothing; the switch changes only where
  the same function is linked from.
