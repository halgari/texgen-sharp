//-------------------------------------------------------------------------------------
// Converter.cs
//
// High-level conversion entry point, modeling the texconv pipeline:
//   load -> CPU transforms -> (resize) -> (generate mips) -> (premultiply)
//        -> (convert/compress per level) -> ScratchImage
//
// Resize, mips, premultiply and block compression run on the GPU (Vulkan). The source
// is uploaded once and every stage stays device-resident; only the final encoded
// blocks come back to the host.
//-------------------------------------------------------------------------------------

using TexGen.Cpu;
using TexGen.Gpu;
using TexGen.Gpu.Vulkan;

namespace TexGen;

/// <summary>Which block-compression codec to use.</summary>
public enum CodecPreference
{
    /// <summary>GPU encoders on hardware GPUs; the DirectXTex CPU codec otherwise.</summary>
    Auto,
    /// <summary>Always the GPU (Vulkan) encoders, even on a software device; fails without one.</summary>
    Gpu,
    /// <summary>Always the DirectXTex CPU codec (texconv's non-GPU encoders).</summary>
    Cpu,
}

public sealed record ConvertOptions
{
    /// <summary>Target DXGI format (texconv -f).</summary>
    public DxgiFormat Format { get; init; } = DxgiFormat.R8G8B8A8_UNORM;
    /// <summary>Mip levels: 1 = base only (default), 0 = full chain, N = first N levels.</summary>
    public int? MipLevels { get; init; }
    /// <summary>Resize target (texconv -w / -h). Null keeps the source size.</summary>
    public int? Width { get; init; }
    public int? Height { get; init; }
    /// <summary>
    /// Treat the source data as sRGB when filtering (resize/mips). Defaults to the source
    /// format's sRGB-ness; set explicitly to override (texconv -srgbi).
    /// </summary>
    public bool? SrgbFilter { get; init; }
    /// <summary>BC7 alpha weighting (texconv -aw).</summary>
    public float? AlphaWeight { get; init; }
    /// <summary>BC7 quick mode — modes 4/5/6 only (texconv -bc q).</summary>
    public bool Bc7Quick { get; init; }
    /// <summary>BC7 also try 3-subset modes 0/2 (texconv -bc x).</summary>
    public bool Bc7Use3Subsets { get; init; }
    /// <summary>Mirror horizontally / vertically (texconv -hflip / -vflip).</summary>
    public bool HFlip { get; init; }
    public bool VFlip { get; init; }
    /// <summary>Channel swizzle mask, e.g. "abgr" or "rgb1" (texconv -swizzle).</summary>
    public string? Swizzle { get; init; }
    /// <summary>Colorkey 0xRRGGBB: matching pixels become transparent black (texconv -c).</summary>
    public uint? ColorKey { get; init; }
    /// <summary>Premultiply color by alpha after mip generation (texconv -pmalpha).</summary>
    public bool PremultiplyAlpha { get; init; }
    /// <summary>Undo premultiplied alpha on the source (texconv -alpha).</summary>
    public bool StraightAlpha { get; init; }
    /// <summary>Block-compression codec choice; <c>-nogpu</c> implies the CPU codec.</summary>
    public CodecPreference Codec { get; init; } = CodecPreference.Auto;
    /// <summary>CPU codec, BC1: alpha below this becomes transparent (texconv -at). Default 0.5.</summary>
    public float? AlphaThreshold { get; init; }
    /// <summary>CPU codec, BC1-3: dither RGB and alpha (texconv -bc d).</summary>
    public bool Dither { get; init; }
    /// <summary>CPU codec, BC1-3: uniform instead of perceptual channel weighting (texconv -bc u).</summary>
    public bool UniformWeighting { get; init; }

    /// <summary>The DirectXTex BC_FLAGS these options select (CPU codec).</summary>
    public BcFlags CpuFlags =>
        (Dither ? BcFlags.DitherRgb | BcFlags.DitherA : 0)
        | (UniformWeighting ? BcFlags.Uniform : 0)
        | (Bc7Use3Subsets ? BcFlags.Use3Subsets : 0)
        | (Bc7Quick ? BcFlags.ForceBc7Mode6 : 0);
}

public static class Converter
{
    private static bool IsBc6h(DxgiFormat f) => f is DxgiFormat.BC6H_UF16 or DxgiFormat.BC6H_SF16;

    /// <summary>True for targets that are encoded from linear float data.</summary>
    private static bool IsFloatTarget(DxgiFormat f) => IsBc6h(f) || PixelConvert.IsFloatFormat(f);

    /// <summary>
    /// Convert a source Image to the requested format/shape. The source must be in the
    /// R8G8B8A8 family (what the image loader produces for LDR files) or linear
    /// R32G32B32A32_FLOAT (what the .hdr loader produces; float targets only).
    /// </summary>
    /// <param name="device">GPU device; defaults to <see cref="GpuDevice.Shared"/> when a GPU stage is needed.</param>
    public static ScratchImage Convert(Image source, ConvertOptions options, GpuDevice? device = null)
    {
        var format = options.Format;
        bool floatSource = source.Format == DxgiFormat.R32G32B32A32_FLOAT;
        if (!floatSource && !source.IsRgba8)
            throw new ArgumentException($"Convert: source must be R8G8B8A8(_SRGB) or R32G32B32A32_FLOAT; got {source.Format}");
        if (!Dxgi.IsCompressed(format) && !PixelConvert.CanEncode(format))
            throw new NotSupportedException($"Convert: output format {format} is not supported");
        if (Dxgi.IsCompressed(format) && !CpuCompressor.Supports(format))
            throw new NotSupportedException($"Convert: compression to {format} is not supported");
        if (floatSource && !IsFloatTarget(format))
            throw new ArgumentException($"Convert: HDR float source supports only BC6H and float targets; got {format}");

        // The swizzle/colorkey/premultiply transforms are RGBA8-only. Reject the
        // combinations that would otherwise fail deep inside a transform.
        bool rgba8OnlyTransform = !string.IsNullOrEmpty(options.Swizzle) || options.ColorKey.HasValue
            || options.PremultiplyAlpha || options.StraightAlpha;
        if (floatSource && rgba8OnlyTransform)
            throw new ArgumentException(
                "Convert: -swizzle/-c/-pmalpha/-alpha are not supported for HDR float sources (RGBA8-only transforms)");
        if (IsFloatTarget(format) && options.PremultiplyAlpha)
            throw new ArgumentException(
                $"Convert: -pmalpha is not supported for BC6H/float targets such as {format} (premultiply runs in linear float after expansion)");

        // CPU transforms, in upstream texconv's relative order (undo-pmalpha, flip,
        // swizzle, colorkey). Like texconv-js, these run before resize so the RGBA8 and
        // HDR-float paths share one code path — only filtered-edge pixels can differ.
        var src = source;
        if (options.StraightAlpha) src = Transforms.PremultiplyAlpha(src, undo: true);
        if (options.HFlip || options.VFlip) src = Transforms.Flip(src, options.HFlip, options.VFlip);
        if (!string.IsNullOrEmpty(options.Swizzle)) src = Transforms.Swizzle(src, options.Swizzle);
        if (options.ColorKey is { } key) src = Transforms.ColorKey(src, key);

        // BC6H / float targets are linear: expand 8-bit sources to linear float up front
        // so resize/mips/encode all run in linear light.
        if (!floatSource && IsFloatTarget(format)) src = Hdr.Rgba8ToLinearFloat(src, options.SrgbFilter ?? true);

        int dstW = options.Width is > 0 ? options.Width.Value : src.Width;
        int dstH = options.Height is > 0 ? options.Height.Value : src.Height;
        bool wantResize = dstW != src.Width || dstH != src.Height;
        int mipRequest = options.MipLevels ?? 1;
        int fullChain = ScratchImage.CountMips(dstW, dstH);
        int mipCount = mipRequest <= 0 ? fullChain : Math.Min(mipRequest, fullChain);
        bool srgbFilter = options.SrgbFilter ?? Dxgi.IsSrgb(src.Format);

        bool compressed = Dxgi.IsCompressed(format);
        // Formats only the CPU codec implements never need the device for encoding.
        bool cpuOnlyFormat = options.Format is DxgiFormat.BC4_SNORM or DxgiFormat.BC5_SNORM;
        bool wantGpuEncode = compressed && !cpuOnlyFormat && options.Codec != CodecPreference.Cpu;
        if (!(wantResize || mipCount > 1 || wantGpuEncode))
        {
            // Pure CPU path: at most a premultiply + pixel format conversion or CPU compression.
            if (options.PremultiplyAlpha) src = Transforms.PremultiplyAlpha(src);
            return ScratchImage.From2D(EncodeOnCpu(src, options));
        }

        device ??= GpuDevice.Shared;
        if (wantGpuEncode && options.Codec == CodecPreference.Gpu && !device.HasVulkan)
            throw new InvalidOperationException($"Convert: the GPU codec was asked for, but there is no Vulkan device ({device.Description})");

        if (device.HasVulkan)
        {
            // Auto mode encodes on the GPU only when it is real hardware.
            bool cpuCodec = compressed && UseCpuCodec(options, device);
            try
            {
                lock (device.Sync) return ConvertOnGpu(device, src, options, dstW, dstH, mipCount, srgbFilter, cpuCodec);
            }
            catch (GpuException ex) when (options.Codec != CodecPreference.Gpu)
            {
                // A failing GPU costs speed, not the conversion. A lost or hung one stays unused
                // from here on; anything else (out of memory, say) is retried next time.
                if (device.Vulkan!.IsLost) device.MarkFailed(ex.Message);
            }
        }

        return ConvertOnCpu(src, options, dstW, dstH, mipCount, srgbFilter);
    }

    /// <summary>
    /// CPU codec when asked for, for formats only it implements (BC4/BC5 SNORM), or — in
    /// Auto mode — when the device is not real GPU hardware.
    /// </summary>
    private static bool UseCpuCodec(ConvertOptions options, GpuDevice device) => options.Codec switch
    {
        CodecPreference.Cpu => true,
        _ when options.Format is DxgiFormat.BC4_SNORM or DxgiFormat.BC5_SNORM => true,
        CodecPreference.Gpu => false,
        _ => !device.IsHardware,
    };

    /// <summary>The whole pipeline without a GPU: resize, mips, premultiply, then the CPU codec.</summary>
    private static ScratchImage ConvertOnCpu(Image src, ConvertOptions options,
        int dstW, int dstH, int mipCount, bool srgbFilter)
    {
        var top = dstW != src.Width || dstH != src.Height ? CpuImageOps.Resize(src, dstW, dstH, srgbFilter) : src;
        var levels = new List<Image>(mipCount) { top };
        for (int i = 1; i < mipCount; i++)
        {
            var prev = levels[^1];
            levels.Add(CpuImageOps.Resize(prev, Math.Max(1, prev.Width >> 1), Math.Max(1, prev.Height >> 1), srgbFilter));
        }

        // Premultiply after mip generation (upstream texconv's stage order).
        if (options.PremultiplyAlpha)
            levels = levels.Select(l => Transforms.PremultiplyAlpha(l)).ToList();

        var outImages = levels.Select(l => EncodeOnCpu(l, options)).ToList();
        return outImages.Count == 1 ? ScratchImage.From2D(outImages[0]) : ScratchImage.FromMipChain(outImages);
    }

    /// <summary>Uncompressed pixel conversion or DirectXTex CPU block compression of one level.</summary>
    private static Image EncodeOnCpu(Image level, ConvertOptions options) => Dxgi.IsCompressed(options.Format)
        ? CpuCompressor.Compress(level, options.Format, options.CpuFlags,
            options.AlphaThreshold ?? CpuCompressor.DefaultAlphaThreshold)
        : PixelConvert.Encode(level, options.Format);

    private static ScratchImage ConvertOnGpu(GpuDevice device, Image src, ConvertOptions options,
        int dstW, int dstH, int mipCount, bool srgbFilter, bool cpuCodec)
    {
        var format = options.Format;
        var textures = new List<GpuTexture>(mipCount + 1);
        var blocks = new List<GpuBlocks>(mipCount);
        try
        {
            // 1. Upload + resize (if requested).
            var tex = GpuTexture.Upload(device, src);
            textures.Add(tex);
            if (dstW != src.Width || dstH != src.Height)
            {
                tex = device.ImageOps.Resize(tex, dstW, dstH, srgbFilter);
                textures.Add(tex);
            }

            // 2. Mip chain by repeated halving.
            var levels = new List<GpuTexture>(mipCount) { tex };
            for (int i = 1; i < mipCount; i++)
            {
                var prev = levels[^1];
                var next = device.ImageOps.Resize(prev, Math.Max(1, prev.Width >> 1), Math.Max(1, prev.Height >> 1), srgbFilter);
                textures.Add(next);
                levels.Add(next);
            }

            // 3. Premultiply after mip generation (upstream texconv's stage order).
            if (options.PremultiplyAlpha)
            {
                // The base level may still be the uploaded source; premultiplying in place is fine
                // because nothing reads the unpremultiplied data after mip generation.
                foreach (var level in levels) device.ImageOps.Premultiply(level);
            }

            // 4. Encode every level (all launches are queued before any download).
            if (!Dxgi.IsCompressed(format) || cpuCodec)
            {
                var outImages = levels.Select(l => EncodeOnCpu(l.Download(), options)).ToList();
                return outImages.Count == 1 ? ScratchImage.From2D(outImages[0]) : ScratchImage.FromMipChain(outImages);
            }

            foreach (var level in levels) blocks.Add(Encode(device, level, options));
            var images = blocks.Select(b => b.Download()).ToList();
            return images.Count == 1 ? ScratchImage.From2D(images[0]) : ScratchImage.FromMipChain(images);
        }
        finally
        {
            foreach (var b in blocks) b.Dispose();
            foreach (var t in textures) t.Dispose();
        }
    }

    /// <summary>Route a compressed-target conversion to the appropriate GPU encoder.</summary>
    private static GpuBlocks Encode(GpuDevice device, GpuTexture level, ConvertOptions options) => options.Format switch
    {
        DxgiFormat.BC6H_UF16 or DxgiFormat.BC6H_SF16 => device.Bc6h.Encode(level, options.Format),
        DxgiFormat.BC7_UNORM or DxgiFormat.BC7_UNORM_SRGB => device.Bc7.Encode(level, options.Format,
            options.AlphaWeight ?? 1f, options.Bc7Quick, options.Bc7Use3Subsets),
        _ => device.Bcn.Encode(level, options.Format),
    };
}
