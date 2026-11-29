//-------------------------------------------------------------------------------------
// Gpu/Bc7Encoder.cs
//
// BC7 GPU encoder: Shaders/bc7_*.comp, ported from the former ILGPU kernels, which
// were a port of texconv-js bc7.wgsl, itself a faithful port of
// DirectXTex/Shaders/BC7Encode.hlsl (REF_DEVICE path: barriers on, no early-out).
// Four kernels run as a pipeline, exactly like BCDirectCompute.cpp:
//
//   TryMode456 -> TryMode137 (mode ids 1,3,7) -> TryMode02 (0,2) -> EncodeBlock
//
// using ping-pong error buffers. Each kernel runs 64-thread groups with a shared
// Bc7Shared[64] scratch array (the HLSL groupshared shared_temp).
//
// Differences from the WGSL original:
//   * Texel loads read the RGBA8 bytes directly and clamp coordinates to the image
//     edge (WGSL did u32(textureLoad * 255.0), which can truncate c/255*255 to c-1,
//     and relied on the implementation's out-of-bounds textureLoad behavior).
//   * Partition-table lookups that WGSL left to index clamping (only reachable for
//     modes that ignore the value) are guarded explicitly.
//   * EncodeBlock has one extra barrier per endpoint-reduction round, so the thread
//     reading the reduced endpoints can't race the next round's writes (the HLSL
//     relied on lockstep execution within a warp).
//   * The cbuffer is a push-constant block. Large images are encoded in batches of
//     blocks (StartBlockId advanced), each submitted on its own, as DirectXTex does.
//-------------------------------------------------------------------------------------

using TexGen.Gpu.Vulkan;

namespace TexGen.Gpu;

/// <summary>The BC7Encode.hlsl cbuffer, the push constants of every pass.</summary>
public struct Bc7Params
{
    public int TexWidth, TexHeight;
    public uint NumBlockX;
    public uint Format;
    public uint ModeId;
    public uint StartBlockId;
    public uint NumTotalBlocks;
    public float AlphaWeight;
}

internal sealed class Bc7Encoder
{
    private const int ThreadGroupSize = 64;

    private readonly VulkanDevice _vk;
    private readonly Kernel _tryMode456;
    private readonly Kernel _tryMode137;
    private readonly Kernel _tryMode02;
    private readonly Kernel _encodeBlock;

    // Ping-pong error buffers, reused across calls and grown on demand.
    private DeviceBuffer? _err1, _err2;
    private long _errBlocks;

    // All constant tables concatenated into one device buffer; the shaders index it via
    // the same Off* offsets (Shaders/bc7_common.glsl).
    private const int OffSectionBit = 0;
    private const int OffSectionBit2 = OffSectionBit + 64;
    private const int OffFixUp = OffSectionBit2 + 64;
    private const int OffFixUpOrdered = OffFixUp + 256;
    private const int OffAWeight = OffFixUpOrdered + 256;
    private const int OffAStep = OffAWeight + 48;
    private readonly DeviceBuffer _tables;

    public unsafe Bc7Encoder(VulkanDevice vk)
    {
        _vk = vk;
        uint[] tables = [.. SectionBit, .. SectionBit2, .. FixUp, .. FixUpOrdered, .. AWeight, .. AStep];
        _tables = vk.Allocate(tables.Length * 4L);
        _tables.Upload<uint>(tables);
        int push = sizeof(Bc7Params);
        _tryMode456 = vk.Kernel("bc7_try_mode456", 4, push);
        _tryMode137 = vk.Kernel("bc7_try_mode137", 4, push);
        _tryMode02 = vk.Kernel("bc7_try_mode02", 4, push);
        _encodeBlock = vk.Kernel("bc7_encode_block", 4, push);
    }

    /// <summary>Encode an RGBA8 texture to BC7; the result stays on the device until downloaded.</summary>
    public GpuBlocks Encode(GpuTexture src, DxgiFormat format, float alphaWeight, bool quick, bool use3Subsets)
    {
        if (format is not (DxgiFormat.BC7_UNORM or DxgiFormat.BC7_UNORM_SRGB))
            throw new NotSupportedException($"Bc7Encoder: unsupported format {format}");
        if (src.IsFloat) throw new ArgumentException("Bc7Encoder: source must be R8G8B8A8_UNORM(_SRGB)");

        bool mode137 = !quick;
        bool mode02 = !quick && use3Subsets;

        int xblocks = Math.Max(1, (src.Width + 3) >> 2);
        int yblocks = Math.Max(1, (src.Height + 3) >> 2);
        int numBlocks = xblocks * yblocks;
        int paddedBlocks = (numBlocks + 3) / 4 * 4; // 4 blocks per group in 456/encode

        EnsureErrorBuffers(paddedBlocks);
        var err1 = _err1!;
        var err2 = _err2!;
        var output = _vk.Allocate((long)paddedBlocks * 16);

        var p = new Bc7Params
        {
            TexWidth = src.Width,
            TexHeight = src.Height,
            NumBlockX = (uint)xblocks,
            Format = (uint)format,
            StartBlockId = 0,
            NumTotalBlocks = (uint)numBlocks,
            AlphaWeight = alphaWeight,
        };
        var input = src.Buffer;

        // Every pass runs over one batch of blocks before the next batch starts.
        for (int first = 0; first < paddedBlocks; first += VulkanDevice.EncodeBatchBlocks)
        {
            int count = Math.Min(VulkanDevice.EncodeBatchBlocks, paddedBlocks - first);
            uint groups4 = (uint)(count / 4); // 456 / encode: 4 blocks per group
            uint groups1 = (uint)count;       // 137 / 02: 1 block per group
            var batch = p with { StartBlockId = (uint)first };

            void Run(Kernel kernel, uint groups, uint modeId, DeviceBuffer inBuf, DeviceBuffer outBuf) =>
                _vk.Dispatch(kernel, groups, 1, batch with { ModeId = modeId }, [input, _tables, inBuf, outBuf]);

            // Pass 1: modes 4/5/6 -> err1
            Run(_tryMode456, groups4, 0, err2, err1);

            // Pass 2: modes 1, 3, 7 (ping-pong err1 <-> err2)
            if (mode137)
            {
                Run(_tryMode137, groups1, 1, err1, err2);
                Run(_tryMode137, groups1, 3, err2, err1);
                Run(_tryMode137, groups1, 7, err1, err2);
            }

            // Pass 3: modes 0, 2 (3-subset)
            if (mode02)
            {
                Run(_tryMode02, groups1, 0, err2, err1);
                Run(_tryMode02, groups1, 2, err1, err2);
            }

            // Pass 4: emit the final blocks.
            Run(_encodeBlock, groups4, 0, mode137 || mode02 ? err2 : err1, output);

            if (count == VulkanDevice.EncodeBatchBlocks) _vk.Flush();
        }

        return new GpuBlocks(src.Width, src.Height, format, output);
    }

    private void EnsureErrorBuffers(int blocks)
    {
        if (_err1 is not null && _errBlocks >= blocks) return;
        // Disposal waits for any queued pass still using the old buffers.
        // Zeroed first: if an allocation below fails, the next call must not reuse these.
        _errBlocks = 0;
        _err1?.Dispose();
        _err2?.Dispose();
        _err1 = _vk.Allocate(blocks * 16L);
        _err2 = _vk.Allocate(blocks * 16L);
        _errBlocks = blocks;
    }

    //---------------------------------------------------------------------------------
    // Constant tables (flattened; generated from bc7.wgsl)
    //---------------------------------------------------------------------------------

    // candidateSectionBit (64 entries)
    private static readonly uint[] SectionBit =
    [
        0xccccu, 0x8888u, 0xeeeeu, 0xecc8u, 0xc880u, 0xfeecu, 0xfec8u, 0xec80u, 0xc800u, 0xffecu, 0xfe80u, 0xe800u, 0xffe8u, 0xff00u, 0xfff0u, 0xf000u,
        0xf710u, 0x8eu, 0x7100u, 0x8ceu, 0x8cu, 0x7310u, 0x3100u, 0x8cceu, 0x88cu, 0x3110u, 0x6666u, 0x366cu, 0x17e8u, 0xff0u, 0x718eu, 0x399cu,
        0xaaaau, 0xf0f0u, 0x5a5au, 0x33ccu, 0x3c3cu, 0x55aau, 0x9696u, 0xa55au, 0x73ceu, 0x13c8u, 0x324cu, 0x3bdcu, 0x6996u, 0xc33cu, 0x9966u, 0x660u,
        0x272u, 0x4e4u, 0x4e40u, 0x2720u, 0xc936u, 0x936cu, 0x39c6u, 0x639cu, 0x9336u, 0x9cc6u, 0x817eu, 0xe718u, 0xccf0u, 0xfccu, 0x7744u, 0xee22u,
    ];

    // candidateSectionBit2 (64 entries)
    private static readonly uint[] SectionBit2 =
    [
        0xaa685050u, 0x6a5a5040u, 0x5a5a4200u, 0x5450a0a8u, 0xa5a50000u, 0xa0a05050u, 0x5555a0a0u, 0x5a5a5050u, 0xaa550000u, 0xaa555500u, 0xaaaa5500u, 0x90909090u, 0x94949494u, 0xa4a4a4a4u, 0xa9a59450u, 0x2a0a4250u,
        0xa5945040u, 0xa425054u, 0xa5a5a500u, 0x55a0a0a0u, 0xa8a85454u, 0x6a6a4040u, 0xa4a45000u, 0x1a1a0500u, 0x50a4a4u, 0xaaa59090u, 0x14696914u, 0x69691400u, 0xa08585a0u, 0xaa821414u, 0x50a4a450u, 0x6a5a0200u,
        0xa9a58000u, 0x5090a0a8u, 0xa8a09050u, 0x24242424u, 0xaa5500u, 0x24924924u, 0x24499224u, 0x50a50a50u, 0x500aa550u, 0xaaaa4444u, 0x66660000u, 0xa5a0a5a0u, 0x50a050a0u, 0x69286928u, 0x44aaaa44u, 0x66666600u,
        0xaa444444u, 0x54a854a8u, 0x95809580u, 0x96969600u, 0xa85454a8u, 0x80959580u, 0xaa141414u, 0x96960000u, 0xaaaa1414u, 0xa05050a0u, 0xa0a5a5a0u, 0x96000000u, 0x40804080u, 0xa9a8a9a8u, 0xaaaaaa44u, 0x2a4a5254u,
    ];

    // candidateFixUpIndex1D (256 entries)
    private static readonly uint[] FixUp =
    [
        15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u,
        15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u,
        15u, 0u, 2u, 0u, 8u, 0u, 2u, 0u, 2u, 0u, 8u, 0u, 8u, 0u, 15u, 0u,
        2u, 0u, 8u, 0u, 2u, 0u, 2u, 0u, 8u, 0u, 8u, 0u, 2u, 0u, 2u, 0u,
        15u, 0u, 15u, 0u, 6u, 0u, 8u, 0u, 2u, 0u, 8u, 0u, 15u, 0u, 15u, 0u,
        2u, 0u, 8u, 0u, 2u, 0u, 2u, 0u, 2u, 0u, 15u, 0u, 15u, 0u, 6u, 0u,
        6u, 0u, 2u, 0u, 6u, 0u, 8u, 0u, 15u, 0u, 15u, 0u, 2u, 0u, 2u, 0u,
        15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 2u, 0u, 2u, 0u, 15u, 0u,
        3u, 15u, 3u, 8u, 15u, 8u, 15u, 3u, 8u, 15u, 3u, 15u, 15u, 3u, 15u, 8u,
        8u, 15u, 8u, 15u, 6u, 15u, 6u, 15u, 6u, 15u, 5u, 15u, 3u, 15u, 3u, 8u,
        3u, 15u, 3u, 8u, 8u, 15u, 15u, 3u, 3u, 15u, 3u, 8u, 6u, 15u, 10u, 8u,
        5u, 3u, 8u, 15u, 8u, 6u, 6u, 10u, 8u, 15u, 5u, 15u, 15u, 10u, 15u, 8u,
        8u, 15u, 15u, 3u, 3u, 15u, 5u, 10u, 6u, 10u, 10u, 8u, 8u, 9u, 15u, 10u,
        15u, 6u, 3u, 15u, 15u, 8u, 5u, 15u, 15u, 3u, 15u, 6u, 15u, 6u, 15u, 8u,
        3u, 15u, 15u, 3u, 5u, 15u, 5u, 15u, 5u, 15u, 8u, 15u, 5u, 15u, 10u, 15u,
        5u, 15u, 10u, 15u, 8u, 15u, 13u, 15u, 15u, 3u, 12u, 15u, 3u, 15u, 3u, 8u,
    ];

    // candidateFixUpIndex1DOrdered (256 entries)
    private static readonly uint[] FixUpOrdered =
    [
        15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u,
        15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u,
        15u, 0u, 2u, 0u, 8u, 0u, 2u, 0u, 2u, 0u, 8u, 0u, 8u, 0u, 15u, 0u,
        2u, 0u, 8u, 0u, 2u, 0u, 2u, 0u, 8u, 0u, 8u, 0u, 2u, 0u, 2u, 0u,
        15u, 0u, 15u, 0u, 6u, 0u, 8u, 0u, 2u, 0u, 8u, 0u, 15u, 0u, 15u, 0u,
        2u, 0u, 8u, 0u, 2u, 0u, 2u, 0u, 2u, 0u, 15u, 0u, 15u, 0u, 6u, 0u,
        6u, 0u, 2u, 0u, 6u, 0u, 8u, 0u, 15u, 0u, 15u, 0u, 2u, 0u, 2u, 0u,
        15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 15u, 0u, 2u, 0u, 2u, 0u, 15u, 0u,
        3u, 15u, 3u, 8u, 8u, 15u, 3u, 15u, 8u, 15u, 3u, 15u, 3u, 15u, 8u, 15u,
        8u, 15u, 8u, 15u, 6u, 15u, 6u, 15u, 6u, 15u, 5u, 15u, 3u, 15u, 3u, 8u,
        3u, 15u, 3u, 8u, 8u, 15u, 3u, 15u, 3u, 15u, 3u, 8u, 6u, 15u, 8u, 10u,
        3u, 5u, 8u, 15u, 6u, 8u, 6u, 10u, 8u, 15u, 5u, 15u, 10u, 15u, 8u, 15u,
        8u, 15u, 3u, 15u, 3u, 15u, 5u, 10u, 6u, 10u, 8u, 10u, 8u, 9u, 10u, 15u,
        6u, 15u, 3u, 15u, 8u, 15u, 5u, 15u, 3u, 15u, 6u, 15u, 6u, 15u, 8u, 15u,
        3u, 15u, 3u, 15u, 5u, 15u, 5u, 15u, 5u, 15u, 8u, 15u, 5u, 15u, 10u, 15u,
        5u, 15u, 10u, 15u, 8u, 15u, 13u, 15u, 3u, 15u, 12u, 15u, 3u, 15u, 3u, 8u,
    ];

    // aWeight (48 entries)
    private static readonly uint[] AWeight =
    [
        0u, 4u, 9u, 13u, 17u, 21u, 26u, 30u, 34u, 38u, 43u, 47u, 51u, 55u, 60u, 64u,
        0u, 9u, 18u, 27u, 37u, 46u, 55u, 64u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        0u, 21u, 43u, 64u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    ];

    // aStep (192 entries)
    private static readonly uint[] AStep =
    [
        0u, 0u, 0u, 1u, 1u, 1u, 1u, 2u, 2u, 2u, 2u, 2u, 3u, 3u, 3u, 3u,
        4u, 4u, 4u, 4u, 5u, 5u, 5u, 5u, 6u, 6u, 6u, 6u, 6u, 7u, 7u, 7u,
        7u, 8u, 8u, 8u, 8u, 9u, 9u, 9u, 9u, 10u, 10u, 10u, 10u, 10u, 11u, 11u,
        11u, 11u, 12u, 12u, 12u, 12u, 13u, 13u, 13u, 13u, 14u, 14u, 14u, 14u, 15u, 15u,
        0u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 2u, 2u,
        2u, 2u, 2u, 2u, 2u, 2u, 2u, 3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u,
        3u, 4u, 4u, 4u, 4u, 4u, 4u, 4u, 4u, 4u, 5u, 5u, 5u, 5u, 5u, 5u,
        5u, 5u, 5u, 6u, 6u, 6u, 6u, 6u, 6u, 6u, 6u, 6u, 7u, 7u, 7u, 7u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 1u, 1u,
        1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u,
        1u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u,
        2u, 2u, 2u, 2u, 2u, 2u, 3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u,
    ];
}
