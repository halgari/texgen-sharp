//-------------------------------------------------------------------------------------
// Gpu/GpuDevice.cs
//
// The device conversions run on: a Vulkan adapter, or none at all, in which case the
// whole pipeline (resize, mips, premultiply, block compression) runs in plain C# on
// the CPU. Vulkan covers NVIDIA, AMD and Intel on Windows and Linux, including the
// Steam Deck and Proton, where CUDA and OpenCL often are not there.
//
// Encoders and pipelines are created lazily and cached for the device's lifetime.
//-------------------------------------------------------------------------------------

using TexGen.Gpu.Vulkan;

namespace TexGen.Gpu;

public enum GpuBackend
{
    /// <summary>The best hardware Vulkan adapter, or the CPU when there is none.</summary>
    Auto,
    /// <summary>A Vulkan adapter, software rasterizers (lavapipe, SwiftShader) included; throws when there is none.</summary>
    Vulkan,
    /// <summary>No GPU: everything runs on the CPU (texconv -nogpu).</summary>
    Cpu,
}

public sealed class GpuDevice : IDisposable
{
    internal VulkanDevice? Vulkan { get; }

    private BcnEncoder? _bcn;
    private Bc7Encoder? _bc7;
    private Bc6hEncoder? _bc6h;
    private ImageKernels? _image;

    private GpuDevice(VulkanDevice? vulkan)
    {
        Vulkan = vulkan;
    }

    /// <summary>True when a Vulkan device is open (possibly a software one).</summary>
    public bool HasVulkan => Vulkan is not null && FailureReason is null;

    /// <summary>True when running on real GPU hardware.</summary>
    public bool IsHardware => HasVulkan && Vulkan!.Adapter.IsHardware;

    /// <summary>Set once the GPU has failed (device lost, hang); conversions then run on the CPU.</summary>
    public string? FailureReason { get; private set; }

    public string Name => Vulkan?.Adapter.Name ?? "CPU";

    public string Description => FailureReason is { } why
        ? $"CPU (Vulkan {Vulkan!.Adapter.Name} failed: {why})"
        : Vulkan is { } v ? $"Vulkan {v.Adapter}" : "CPU";

    /// <summary>
    /// Serializes pipeline work on this device: the cached encoders reuse scratch
    /// buffers, so concurrent conversions on one device must not interleave.
    /// </summary>
    internal Lock Sync { get; } = new();

    private VulkanDevice Vk => Vulkan is { } v && FailureReason is null
        ? v
        : throw new InvalidOperationException($"{Description}: no Vulkan device for GPU work");

    internal BcnEncoder Bcn => _bcn ??= new BcnEncoder(Vk);
    internal Bc7Encoder Bc7 => _bc7 ??= new Bc7Encoder(Vk);
    internal Bc6hEncoder Bc6h => _bc6h ??= new Bc6hEncoder(Vk);
    internal ImageKernels ImageOps => _image ??= new ImageKernels(Vk);

    /// <summary>Stop using the GPU for the rest of this device's life.</summary>
    internal void MarkFailed(string reason) => FailureReason ??= reason;

    /// <summary>
    /// Create a device. <paramref name="adapterIndex"/> selects among <see cref="ListAdapters"/>
    /// (texconv -gpu N); null picks the best hardware adapter. Ignored for <see cref="GpuBackend.Cpu"/>.
    /// </summary>
    public static GpuDevice Create(GpuBackend backend = GpuBackend.Auto, int? adapterIndex = null)
    {
        if (backend == GpuBackend.Cpu) return new GpuDevice(null);
        var vulkan = VulkanDevice.Create(adapterIndex, allowSoftware: backend == GpuBackend.Vulkan);
        if (vulkan is null && backend == GpuBackend.Vulkan)
            throw new InvalidOperationException("No Vulkan adapter is available");
        return new GpuDevice(vulkan);
    }

    /// <summary>Every Vulkan adapter texgen can use, best first (the -gpu index).</summary>
    public static IReadOnlyList<string> ListAdapters() =>
        VulkanDevice.ListAdapters().Select(a => $"{a.Index}: {a}").ToList();

    private static GpuDevice? _shared;
    private static readonly Lock SharedLock = new();

    /// <summary>A lazily created process-wide device (<see cref="GpuBackend.Auto"/>).</summary>
    public static GpuDevice Shared
    {
        get
        {
            lock (SharedLock) return _shared ??= Create();
        }
    }

    public void Dispose() => Vulkan?.Dispose();
}
