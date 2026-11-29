#!/usr/bin/env bash
# Compile every compute shader here to SPIR-V in spv/, which is checked in and embedded in
# TexGen.Core, so building the library needs no shader compiler. Run after editing a shader.
# Needs glslc (shaderc) and spirv-val (SPIRV-Tools): `pacman -S shaderc spirv-tools`,
# `apt install glslc spirv-tools`, or the Vulkan SDK.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p spv
for f in *.comp; do
    out="spv/${f%.comp}.spv"
    glslc --target-env=vulkan1.1 -O -fshader-stage=compute "$f" -o "$out"
    spirv-val --target-env vulkan1.1 "$out"
done
echo "compiled $(ls *.comp | wc -l) shaders into spv/"
