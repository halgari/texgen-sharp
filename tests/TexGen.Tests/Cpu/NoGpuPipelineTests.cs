//-------------------------------------------------------------------------------------
// The pipeline on a machine without a GPU: resize, mips, premultiply and the CPU codec,
// all in plain C#.
//-------------------------------------------------------------------------------------

using TexGen.Cpu;
using TexGen.Decoders;
using TexGen.Gpu;

namespace TexGen.Tests.Cpu;

public class NoGpuPipelineTests
{
    [Fact]
    public void ResizeMipsAndBc7RunWithoutAGpu()
    {
        using var cpu = GpuDevice.Create(GpuBackend.Cpu);
        Assert.False(cpu.HasVulkan);
        var s = Converter.Convert(TestImages.Gradient(128, 128),
            new ConvertOptions { Format = DxgiFormat.BC7_UNORM, Width = 64, Height = 64, MipLevels = 0 }, cpu);
        Assert.Equal(7, s.Metadata.MipLevels);
        Assert.Equal(64, s.Images[0].Width);
        var expected = CpuImageOps.Resize(TestImages.Gradient(128, 128), 64, 64, false);
        double q = TestImages.Psnr(expected, Bc7Decoder.Decode(s.BaseImage));
        Assert.True(q > 40, $"{q:F2} dB");
    }

    [Fact]
    public void GpuCodecWithoutAGpuIsAnError()
    {
        using var cpu = GpuDevice.Create(GpuBackend.Cpu);
        Assert.Throws<InvalidOperationException>(() => Converter.Convert(TestImages.Gradient(8, 8),
            new ConvertOptions { Format = DxgiFormat.BC1_UNORM, Codec = CodecPreference.Gpu }, cpu));
    }

    [Fact]
    public void SrgbDownsampleAveragesInLinearLight()
    {
        var img = Image.Create(DxgiFormat.R8G8B8A8_UNORM, 2, 2);
        byte[] px = [0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255];
        px.CopyTo(img.Pixels, 0);
        Assert.Equal(128, CpuImageOps.Resize(img, 1, 1, false).Pixels[0]);
        Assert.Equal(188, CpuImageOps.Resize(img, 1, 1, true).Pixels[0]);
    }
}
