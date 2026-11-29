//-------------------------------------------------------------------------------------
// Gpu/BcnEncoder.cs
//
// BC1/BC2/BC3/BC4/BC5 GPU encoders (Shaders/bcn.comp, a port of texconv-js bcn.wgsl). DirectXTex
// has no GPU reference for these (it compresses them on the CPU), so they follow
// the texconv-js design:
//
// One thread per 4x4 block. Endpoints come from the per-block bounding box with a
// small inset (the van Waveren real-time DXT approach); indices are nearest-palette.
// Palettes match the D3D/DirectXTex decode so output is valid for any DDS consumer:
//   BC1 4-color: p0=c0, p1=c1, p2=(2c0+c1)/3, p3=(c0+2c1)/3
//   BC4 8-value: p0=r0, p1=r1, p2=(6r0+r1)/7 ... p7=(r0+6r1)/7  (r0>r1)
//-------------------------------------------------------------------------------------

using TexGen.Gpu.Vulkan;

namespace TexGen.Gpu;

/// <summary>Push constants of bcn.comp.</summary>
public struct BcnParams
{
    public int Width, Height, NumBlockX, NumTotalBlocks;
    /// <summary>Which encoder: see the Mode* constants.</summary>
    public int Mode;
    /// <summary>Threads per dispatch row (groups in X times 64), for grids taller than one row.</summary>
    public uint RowStride;
}

internal sealed class BcnEncoder
{
    private const int ModeBC1 = 1, ModeBC2 = 2, ModeBC3 = 3, ModeBC4 = 4, ModeBC5 = 5;

    private readonly VulkanDevice _vk;
    private readonly Kernel _kernel;

    public unsafe BcnEncoder(VulkanDevice vk)
    {
        _vk = vk;
        _kernel = vk.Kernel("bcn", 2, sizeof(BcnParams));
    }

    public static bool Supports(DxgiFormat format) => ModeFor(format) != 0;

    private static int ModeFor(DxgiFormat format) => format switch
    {
        DxgiFormat.BC1_UNORM or DxgiFormat.BC1_UNORM_SRGB => ModeBC1,
        DxgiFormat.BC2_UNORM or DxgiFormat.BC2_UNORM_SRGB => ModeBC2,
        DxgiFormat.BC3_UNORM or DxgiFormat.BC3_UNORM_SRGB => ModeBC3,
        DxgiFormat.BC4_UNORM => ModeBC4,
        DxgiFormat.BC5_UNORM => ModeBC5,
        _ => 0,
    };

    /// <summary>Encode an RGBA8 texture; the result stays on the device until downloaded.</summary>
    public GpuBlocks Encode(GpuTexture src, DxgiFormat format)
    {
        int mode = ModeFor(format);
        if (mode == 0) throw new NotSupportedException($"BcnEncoder: unsupported format {format}");
        if (src.IsFloat) throw new ArgumentException("BcnEncoder: source must be R8G8B8A8_UNORM(_SRGB)");

        int xblocks = Math.Max(1, (src.Width + 3) >> 2);
        int yblocks = Math.Max(1, (src.Height + 3) >> 2);
        int numBlocks = xblocks * yblocks;
        int wordsPerBlock = Dxgi.BlockBytes(format) / 4;

        var output = _vk.Allocate((long)numBlocks * wordsPerBlock * 4);
        var (gx, gy) = _vk.Grid((numBlocks + 63) / 64);
        var p = new BcnParams
        {
            Width = src.Width,
            Height = src.Height,
            NumBlockX = xblocks,
            NumTotalBlocks = numBlocks,
            Mode = mode,
            RowStride = gx * 64,
        };
        _vk.Dispatch(_kernel, gx, gy, p, [src.Buffer, output]);
        return new GpuBlocks(src.Width, src.Height, format, output);
    }
}
