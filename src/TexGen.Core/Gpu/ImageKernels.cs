//-------------------------------------------------------------------------------------
// Gpu/ImageKernels.cs
//
// GPU box-filter resize / mip downsample (port of texconv-js resize.wgsl) plus a
// premultiply-alpha kernel for texconv -pmalpha, which runs after mip generation.
// One thread per destination texel; each averages its source footprint, optionally
// linearizing sRGB before averaging (and re-encoding after) so mip colors are correct.
// The shaders are Shaders/resize_*.comp and premultiply.comp; CpuImageOps is the same
// arithmetic for machines without a GPU.
//-------------------------------------------------------------------------------------

using TexGen.Gpu.Vulkan;

namespace TexGen.Gpu;

/// <summary>Push constants of resize_rgba8 / resize_f32.</summary>
public struct ResizeParams
{
    public int SrcW, SrcH, DstW, DstH;
    /// <summary>1 = treat data as sRGB during averaging (RGBA8 path only).</summary>
    public int Srgb;
}

internal sealed class ImageKernels
{
    private struct PremultiplyParams
    {
        public uint Count;
        public uint RowStride;
    }

    private readonly VulkanDevice _vk;
    private readonly Kernel _resize;
    private readonly Kernel _resizeF32;
    private readonly Kernel _premultiply;

    public unsafe ImageKernels(VulkanDevice vk)
    {
        _vk = vk;
        _resize = vk.Kernel("resize_rgba8", 2, sizeof(ResizeParams));
        _resizeF32 = vk.Kernel("resize_f32", 2, sizeof(ResizeParams));
        _premultiply = vk.Kernel("premultiply", 1, sizeof(PremultiplyParams));
    }

    /// <summary>Box-filter resize to (dstW, dstH). HDR float data is always filtered linearly.</summary>
    public GpuTexture Resize(GpuTexture src, int dstW, int dstH, bool srgb)
    {
        var dst = GpuTexture.Allocate(_vk, dstW, dstH, src.Format);
        var p = new ResizeParams { SrcW = src.Width, SrcH = src.Height, DstW = dstW, DstH = dstH, Srgb = srgb && !src.IsFloat ? 1 : 0 };
        _vk.Dispatch(src.IsFloat ? _resizeF32 : _resize, (uint)((dstW + 7) / 8), (uint)((dstH + 7) / 8), p,
            [src.Buffer, dst.Buffer]);
        return dst;
    }

    /// <summary>Premultiply color by alpha in place (RGBA8 only).</summary>
    public void Premultiply(GpuTexture tex)
    {
        if (tex.IsFloat) throw new InvalidOperationException("Premultiply: RGBA8 textures only");
        long count = (long)tex.Width * tex.Height;
        var (gx, gy) = _vk.Grid((count + 63) / 64);
        _vk.Dispatch(_premultiply, gx, gy, new PremultiplyParams { Count = (uint)count, RowStride = gx * 64 }, [tex.Buffer]);
    }
}
