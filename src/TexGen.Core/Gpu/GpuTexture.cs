//-------------------------------------------------------------------------------------
// Gpu/GpuTexture.cs
//
// Device-resident images. A GpuTexture is either packed RGBA8 (one uint per pixel,
// R in the low byte — the layout of an R8G8B8A8 Image's bytes) or linear RGBA32F
// (four floats per pixel), held in a Vulkan storage buffer. The pipeline uploads the
// source once, then resizes, generates mips, and encodes without round-tripping
// through host memory; only the final encoded blocks are downloaded (GpuBlocks).
//-------------------------------------------------------------------------------------

using TexGen.Gpu.Vulkan;

namespace TexGen.Gpu;

public sealed class GpuTexture : IDisposable
{
    public int Width { get; }
    public int Height { get; }
    /// <summary>Format of the host Image this texture mirrors (RGBA8 family or R32G32B32A32_FLOAT).</summary>
    public DxgiFormat Format { get; }
    public bool IsFloat => Format == DxgiFormat.R32G32B32A32_FLOAT;

    internal DeviceBuffer Buffer { get; }

    /// <summary>Bytes of pixel data (the buffer itself may be padded).</summary>
    internal long Bytes => (long)Width * Height * (IsFloat ? 16 : 4);

    private GpuTexture(int width, int height, DxgiFormat format, DeviceBuffer buffer)
    {
        Width = width;
        Height = height;
        Format = format;
        Buffer = buffer;
    }

    internal static GpuTexture Allocate(VulkanDevice vk, int width, int height, DxgiFormat format)
    {
        long bytes = (long)width * height * (format == DxgiFormat.R32G32B32A32_FLOAT ? 16 : 4);
        return new GpuTexture(width, height, format, vk.Allocate(bytes));
    }

    /// <summary>Upload an R8G8B8A8(_SRGB) or R32G32B32A32_FLOAT image.</summary>
    public static GpuTexture Upload(GpuDevice device, Image image)
    {
        if (!image.IsRgba8 && image.Format != DxgiFormat.R32G32B32A32_FLOAT)
            throw new ArgumentException($"GpuTexture: source must be R8G8B8A8(_SRGB) or R32G32B32A32_FLOAT; got {image.Format}");
        var vk = device.Vulkan ?? throw new InvalidOperationException("GpuTexture: the device has no Vulkan adapter");
        var tex = Allocate(vk, image.Width, image.Height, image.Format);
        tex.Buffer.Upload<byte>(image.Pixels.AsSpan(0, image.SlicePitch));
        return tex;
    }

    /// <summary>Copy the texture back into a host Image of the same format.</summary>
    public Image Download()
    {
        var img = Image.Create(Format, Width, Height);
        Buffer.Download(img.Pixels.AsSpan(0, img.SlicePitch));
        return img;
    }

    public void Dispose() => Buffer.Dispose();
}

/// <summary>Encoded BC blocks still resident on the device (block-raster order).</summary>
public sealed class GpuBlocks : IDisposable
{
    public int Width { get; }
    public int Height { get; }
    public DxgiFormat Format { get; }
    internal DeviceBuffer Buffer { get; }

    internal GpuBlocks(int width, int height, DxgiFormat format, DeviceBuffer buffer)
    {
        Width = width;
        Height = height;
        Format = format;
        Buffer = buffer;
    }

    /// <summary>Download into a compressed host Image (buffer pitch == image row pitch).</summary>
    public Image Download()
    {
        var img = Image.Create(Format, Width, Height);
        Buffer.Download(img.Pixels.AsSpan(0, img.SlicePitch));
        return img;
    }

    public void Dispose() => Buffer.Dispose();
}
