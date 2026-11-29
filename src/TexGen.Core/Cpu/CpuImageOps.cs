//-------------------------------------------------------------------------------------
// Cpu/CpuImageOps.cs
//
// Resize / mip downsample and premultiply for machines without a usable GPU: the same
// box filter and rounding as the Vulkan shaders (Gpu/Shaders/resize_*.comp), run row-
// parallel on the CPU. Used together with CpuCompressor, so a conversion without a
// GPU never pays for emulating one.
//-------------------------------------------------------------------------------------

using System.Runtime.InteropServices;

namespace TexGen.Cpu;

internal static class CpuImageOps
{
    /// <summary>Box-filter resize of an RGBA8 or RGBA32F image; sRGB averaging applies to RGBA8 only.</summary>
    public static Image Resize(Image src, int dstW, int dstH, bool srgb)
    {
        var dst = Image.Create(src.Format, dstW, dstH);
        if (src.Format == DxgiFormat.R32G32B32A32_FLOAT) ResizeF32(src, dst);
        else if (src.IsRgba8) ResizeRgba8(src, dst, srgb);
        else throw new ArgumentException($"CpuImageOps.Resize: unsupported format {src.Format}");
        return dst;
    }

    private static void Footprint(int sw, int sh, int dw, int dh, int x, int y, out int x0, out int x1, out int y0, out int y1)
    {
        x0 = (int)((long)x * sw / dw);
        y0 = (int)((long)y * sh / dh);
        x1 = (int)((long)(x + 1) * sw / dw);
        y1 = (int)((long)(y + 1) * sh / dh);
        x1 = Math.Min(Math.Max(x1, x0 + 1), sw);
        y1 = Math.Min(Math.Max(y1, y0 + 1), sh);
    }

    private static float SrgbToLinear(float c) =>
        c <= 0.04045f ? c / 12.92f : MathF.Pow((c + 0.055f) / 1.055f, 2.4f);

    private static float LinearToSrgb(float c) =>
        c <= 0.0031308f ? c * 12.92f : 1.055f * MathF.Pow(c, 1f / 2.4f) - 0.055f;

    private static uint Quantize(float c) => (uint)MathF.Round(Math.Clamp(c, 0f, 1f) * 255f);

    private static void ResizeRgba8(Image src, Image dst, bool srgb)
    {
        int sw = src.Width, sh = src.Height, dw = dst.Width, dh = dst.Height;
        // sRGB decode through a 256-entry table: identical results, a fraction of the pow calls.
        var toLinear = new float[256];
        for (int i = 0; i < 256; i++) toLinear[i] = srgb ? SrgbToLinear(i / 255f) : i / 255f;
        Parallel.For(0, dh, y =>
        {
            var s = MemoryMarshal.Cast<byte, uint>(src.Pixels.AsSpan(0, src.SlicePitch));
            var d = MemoryMarshal.Cast<byte, uint>(dst.Pixels.AsSpan(0, dst.SlicePitch));
            for (int x = 0; x < dw; x++)
            {
                Footprint(sw, sh, dw, dh, x, y, out int x0, out int x1, out int y0, out int y1);
                float r = 0, g = 0, b = 0, a = 0;
                for (int sy = y0; sy < y1; sy++)
                {
                    var row = s.Slice(sy * sw, sw);
                    for (int sx = x0; sx < x1; sx++)
                    {
                        uint t = row[sx];
                        r += toLinear[t & 0xFF];
                        g += toLinear[(t >> 8) & 0xFF];
                        b += toLinear[(t >> 16) & 0xFF];
                        a += (t >> 24) / 255f;
                    }
                }
                float n = (x1 - x0) * (y1 - y0);
                r /= n; g /= n; b /= n; a /= n;
                if (srgb)
                {
                    r = LinearToSrgb(r);
                    g = LinearToSrgb(g);
                    b = LinearToSrgb(b);
                }
                d[y * dw + x] = Quantize(r) | (Quantize(g) << 8) | (Quantize(b) << 16) | (Quantize(a) << 24);
            }
        });
    }

    private static void ResizeF32(Image src, Image dst)
    {
        int sw = src.Width, sh = src.Height, dw = dst.Width, dh = dst.Height;
        Parallel.For(0, dh, y =>
        {
            var s = MemoryMarshal.Cast<byte, float>(src.Pixels.AsSpan(0, src.SlicePitch));
            var d = MemoryMarshal.Cast<byte, float>(dst.Pixels.AsSpan(0, dst.SlicePitch));
            for (int x = 0; x < dw; x++)
            {
                Footprint(sw, sh, dw, dh, x, y, out int x0, out int x1, out int y0, out int y1);
                float r = 0, g = 0, b = 0, a = 0;
                for (int sy = y0; sy < y1; sy++)
                {
                    for (int sx = x0; sx < x1; sx++)
                    {
                        int i = (sy * sw + sx) * 4;
                        r += s[i];
                        g += s[i + 1];
                        b += s[i + 2];
                        a += s[i + 3];
                    }
                }
                float n = (x1 - x0) * (y1 - y0);
                int o = (y * dw + x) * 4;
                d[o] = r / n;
                d[o + 1] = g / n;
                d[o + 2] = b / n;
                d[o + 3] = a / n;
            }
        });
    }
}
