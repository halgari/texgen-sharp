//-------------------------------------------------------------------------------------
// Gpu/Vulkan/VulkanDevice.cs
//
// The whole of texgen's use of Vulkan: one compute queue, storage buffers, and compute
// pipelines built from the SPIR-V embedded in this assembly. Work is recorded into a
// single command buffer and submitted when the host needs a result (a download) or
// the batch grows large; every dispatch and copy is followed by a full memory barrier,
// so passes see each other's writes in recording order, as ILGPU's stream did.
//
// Descriptors are pushed per dispatch (VK_KHR_push_descriptor), so there are no pools
// or sets to manage. Buffers disposed while recorded work may still use them are freed
// after the next submission completes.
//-------------------------------------------------------------------------------------

using System.Runtime.InteropServices;
using Silk.NET.Core;
using Silk.NET.Core.Native;
using Silk.NET.Vulkan;
using Silk.NET.Vulkan.Extensions.KHR;
using VkBufferHandle = Silk.NET.Vulkan.Buffer;

namespace TexGen.Gpu.Vulkan;

/// <summary>A Vulkan call failed, or the device was lost.</summary>
public sealed class GpuException(string message) : Exception(message);

/// <summary>A Vulkan adapter as enumeration saw it.</summary>
public sealed record VulkanAdapter(int Index, string Name, PhysicalDeviceType Type, string Driver)
{
    /// <summary>A real GPU, not a software rasterizer such as lavapipe or SwiftShader.</summary>
    public bool IsHardware => Type != PhysicalDeviceType.Cpu;

    public override string ToString() => $"{Name} ({Type}, {Driver})";
}

internal sealed unsafe class VulkanDevice : IDisposable
{
    private const string PushDescriptorExtension = "VK_KHR_push_descriptor";
    // Submit early once this many commands are queued, so a long mip chain doesn't build
    // one enormous command buffer before anything runs.
    private const int MaxCommandsPerSubmit = 512;
    // A pass that takes longer than this is treated as a hung device.
    private static readonly ulong FenceTimeoutNs = (ulong)TimeSpan.FromMinutes(2).Ticks * 100;

    internal readonly Vk Vk;
    private readonly Instance _instance;
    private readonly PhysicalDevice _physical;
    internal readonly Device Device;
    private readonly Queue _queue;
    private readonly KhrPushDescriptor _push;
    private readonly CommandPool _pool;
    private readonly CommandBuffer _cmd;
    private readonly Fence _fence;
    private readonly PhysicalDeviceMemoryProperties _memory;
    private readonly Dictionary<string, Kernel> _kernels = new();
    private readonly List<DeviceBuffer> _deferredFree = new();
    private readonly Lock _lock = new();
    private bool _recording;
    private int _queued;
    private bool _lost;

    public VulkanAdapter Adapter { get; }
    /// <summary>The device hung or was lost; nothing more can run on it.</summary>
    public bool IsLost => _lost;
    /// <summary>Largest workgroup count in X a single dispatch may use.</summary>
    public uint MaxGroupsX { get; }

    private VulkanDevice(Vk vk, Instance instance, PhysicalDevice physical, VulkanAdapter adapter, uint family)
    {
        Vk = vk;
        _instance = instance;
        _physical = physical;
        Adapter = adapter;

        vk.GetPhysicalDeviceProperties(physical, out var props);
        MaxGroupsX = Math.Min(props.Limits.MaxComputeWorkGroupCount[0], 65535u);
        vk.GetPhysicalDeviceMemoryProperties(physical, out _memory);

        float priority = 1f;
        var queueInfo = new DeviceQueueCreateInfo
        {
            SType = StructureType.DeviceQueueCreateInfo,
            QueueFamilyIndex = family,
            QueueCount = 1,
            PQueuePriorities = &priority,
        };
        var extName = (byte*)SilkMarshal.StringToPtr(PushDescriptorExtension);
        try
        {
            var deviceInfo = new DeviceCreateInfo
            {
                SType = StructureType.DeviceCreateInfo,
                QueueCreateInfoCount = 1,
                PQueueCreateInfos = &queueInfo,
                EnabledExtensionCount = 1,
                PpEnabledExtensionNames = &extName,
            };
            Check(vk.CreateDevice(physical, &deviceInfo, null, out Device), "vkCreateDevice");
        }
        finally
        {
            SilkMarshal.Free((nint)extName);
        }

        vk.GetDeviceQueue(Device, family, 0, out _queue);
        if (!vk.TryGetDeviceExtension(instance, Device, out _push))
            throw new GpuException($"{PushDescriptorExtension} could not be loaded");

        var poolInfo = new CommandPoolCreateInfo
        {
            SType = StructureType.CommandPoolCreateInfo,
            QueueFamilyIndex = family,
            Flags = CommandPoolCreateFlags.ResetCommandBufferBit,
        };
        Check(vk.CreateCommandPool(Device, &poolInfo, null, out _pool), "vkCreateCommandPool");
        var allocInfo = new CommandBufferAllocateInfo
        {
            SType = StructureType.CommandBufferAllocateInfo,
            CommandPool = _pool,
            Level = CommandBufferLevel.Primary,
            CommandBufferCount = 1,
        };
        Check(vk.AllocateCommandBuffers(Device, &allocInfo, out _cmd), "vkAllocateCommandBuffers");
        var fenceInfo = new FenceCreateInfo { SType = StructureType.FenceCreateInfo };
        Check(vk.CreateFence(Device, &fenceInfo, null, out _fence), "vkCreateFence");
    }

    //---------------------------------------------------------------------------------
    // Creation and enumeration
    //---------------------------------------------------------------------------------

    /// <summary>
    /// Every adapter that can run texgen (Vulkan 1.1, a compute queue, push descriptors),
    /// best first: discrete, integrated, virtual, then software. Empty when there is no
    /// Vulkan loader or driver at all.
    /// </summary>
    public static IReadOnlyList<VulkanAdapter> ListAdapters()
    {
        if (!TryCreateInstance(out var vk, out var instance)) return [];
        try
        {
            return Usable(vk!, instance).Select(u => u.Adapter).ToList();
        }
        finally
        {
            vk!.DestroyInstance(instance, null);
            vk.Dispose();
        }
    }

    /// <summary>
    /// Open adapter <paramref name="index"/> of <see cref="ListAdapters"/>, or the best
    /// hardware adapter when it is null. Returns null when there is none.
    /// </summary>
    public static VulkanDevice? Create(int? index, bool allowSoftware)
    {
        if (!TryCreateInstance(out var vk, out var instance)) return null;
        try
        {
            var usable = Usable(vk!, instance);
            (PhysicalDevice Device, VulkanAdapter Adapter, uint Family)? pick;
            if (index is { } i)
            {
                if (i < 0 || i >= usable.Count)
                    throw new ArgumentOutOfRangeException(nameof(index),
                        $"GPU adapter {i} not found ({usable.Count} Vulkan adapter(s) available)");
                pick = usable[i];
            }
            else
            {
                pick = usable.FirstOrDefault(u => allowSoftware || u.Adapter.IsHardware) is { Adapter: not null } u ? u : null;
            }
            if (pick is null)
            {
                vk!.DestroyInstance(instance, null);
                vk.Dispose();
                return null;
            }
            return new VulkanDevice(vk!, instance, pick.Value.Device, pick.Value.Adapter, pick.Value.Family);
        }
        catch
        {
            vk!.DestroyInstance(instance, null);
            vk.Dispose();
            throw;
        }
    }

    private static bool TryCreateInstance(out Vk? vk, out Instance instance)
    {
        instance = default;
        try
        {
            vk = Vk.GetApi();
        }
        catch (Exception)
        {
            // No Vulkan loader (libvulkan.so.1 / vulkan-1.dll) on this machine.
            vk = null;
            return false;
        }

        var appName = (byte*)SilkMarshal.StringToPtr("texgen");
        var layer = (byte*)SilkMarshal.StringToPtr("VK_LAYER_KHRONOS_validation");
        try
        {
            var app = new ApplicationInfo
            {
                SType = StructureType.ApplicationInfo,
                PApplicationName = appName,
                PEngineName = appName,
                ApiVersion = Vk.Version11,
            };
            var info = new InstanceCreateInfo { SType = StructureType.InstanceCreateInfo, PApplicationInfo = &app };
            // TEXGEN_VULKAN_VALIDATION=1 turns on the Khronos validation layer when it is installed.
            if (Environment.GetEnvironmentVariable("TEXGEN_VULKAN_VALIDATION") == "1" && HasLayer(vk, "VK_LAYER_KHRONOS_validation"))
            {
                info.EnabledLayerCount = 1;
                info.PpEnabledLayerNames = &layer;
            }
            if (vk.CreateInstance(&info, null, out instance) == Result.Success) return true;
        }
        catch (Exception)
        {
            // A loader with no driver can fail in odd ways; either way there is no device.
        }
        finally
        {
            SilkMarshal.Free((nint)appName);
            SilkMarshal.Free((nint)layer);
        }
        vk.Dispose();
        vk = null;
        return false;
    }

    private static bool HasLayer(Vk vk, string name)
    {
        uint count = 0;
        vk.EnumerateInstanceLayerProperties(&count, null);
        var layers = new LayerProperties[count];
        fixed (LayerProperties* p = layers) vk.EnumerateInstanceLayerProperties(&count, p);
        foreach (var l in layers)
            if (SilkMarshal.PtrToString((nint)l.LayerName) == name) return true;
        return false;
    }

    private static List<(PhysicalDevice Device, VulkanAdapter Adapter, uint Family)> Usable(Vk vk, Instance instance)
    {
        uint count = 0;
        vk.EnumeratePhysicalDevices(instance, &count, null);
        var devices = new PhysicalDevice[count];
        fixed (PhysicalDevice* p = devices) vk.EnumeratePhysicalDevices(instance, &count, p);

        var found = new List<(PhysicalDevice, VulkanAdapter, uint, int)>();
        foreach (var d in devices)
        {
            vk.GetPhysicalDeviceProperties(d, out var props);
            if (props.ApiVersion < Vk.Version11) continue;
            if (props.Limits.MaxComputeWorkGroupInvocations < 64 || props.Limits.MaxComputeWorkGroupSize[0] < 64) continue;
            if (!HasDeviceExtension(vk, d, PushDescriptorExtension)) continue;
            if (ComputeFamily(vk, d) is not { } family) continue;

            string name = SilkMarshal.PtrToString((nint)props.DeviceName) ?? "unknown";
            var adapter = new VulkanAdapter(0, name, props.DeviceType, DriverVersion(props));
            int rank = props.DeviceType switch
            {
                PhysicalDeviceType.DiscreteGpu => 0,
                PhysicalDeviceType.IntegratedGpu => 1,
                PhysicalDeviceType.VirtualGpu => 2,
                PhysicalDeviceType.Cpu => 4,
                _ => 3,
            };
            found.Add((d, adapter, family, rank));
        }
        // Stable sort: equal ranks keep the driver's order.
        return found.OrderBy(f => f.Item4)
            .Select((f, i) => (f.Item1, f.Item2 with { Index = i }, f.Item3))
            .ToList();
    }

    private static string DriverVersion(PhysicalDeviceProperties props) =>
        $"Vulkan {props.ApiVersion >> 22 & 0x7F}.{props.ApiVersion >> 12 & 0x3FF}";

    private static bool HasDeviceExtension(Vk vk, PhysicalDevice d, string name)
    {
        uint count = 0;
        vk.EnumerateDeviceExtensionProperties(d, (byte*)null, &count, null);
        var exts = new ExtensionProperties[count];
        fixed (ExtensionProperties* p = exts) vk.EnumerateDeviceExtensionProperties(d, (byte*)null, &count, p);
        foreach (var e in exts)
            if (SilkMarshal.PtrToString((nint)e.ExtensionName) == name) return true;
        return false;
    }

    private static uint? ComputeFamily(Vk vk, PhysicalDevice d)
    {
        uint count = 0;
        vk.GetPhysicalDeviceQueueFamilyProperties(d, &count, null);
        var families = new QueueFamilyProperties[count];
        fixed (QueueFamilyProperties* p = families) vk.GetPhysicalDeviceQueueFamilyProperties(d, &count, p);
        // Prefer the graphics+compute family: it is the one every driver schedules best.
        for (uint i = 0; i < count; i++)
            if (families[i].QueueFlags.HasFlag(QueueFlags.ComputeBit) && families[i].QueueFlags.HasFlag(QueueFlags.GraphicsBit))
                return i;
        for (uint i = 0; i < count; i++)
            if (families[i].QueueFlags.HasFlag(QueueFlags.ComputeBit))
                return i;
        return null;
    }

    //---------------------------------------------------------------------------------
    // Buffers
    //---------------------------------------------------------------------------------

    /// <summary>A device-local storage buffer of at least <paramref name="bytes"/> bytes.</summary>
    public DeviceBuffer Allocate(long bytes) =>
        CreateBuffer(bytes, BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferSrcBit | BufferUsageFlags.TransferDstBit,
            MemoryPropertyFlags.DeviceLocalBit, MemoryPropertyFlags.None, staging: false);

    private DeviceBuffer CreateStaging(long bytes, bool readback) =>
        CreateBuffer(bytes, BufferUsageFlags.TransferSrcBit | BufferUsageFlags.TransferDstBit,
            MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit,
            readback ? MemoryPropertyFlags.HostCachedBit : MemoryPropertyFlags.None, staging: true);

    private DeviceBuffer CreateBuffer(long bytes, BufferUsageFlags usage, MemoryPropertyFlags required,
        MemoryPropertyFlags preferred, bool staging)
    {
        ulong size = (ulong)Math.Max(16, (bytes + 15) & ~15L);
        var info = new BufferCreateInfo
        {
            SType = StructureType.BufferCreateInfo,
            Size = size,
            Usage = usage,
            SharingMode = SharingMode.Exclusive,
        };
        VkBufferHandle buffer;
        Check(Vk.CreateBuffer(Device, &info, null, &buffer), "vkCreateBuffer");
        Vk.GetBufferMemoryRequirements(Device, buffer, out var req);
        uint type = FindMemoryType(req.MemoryTypeBits, required | preferred)
            ?? FindMemoryType(req.MemoryTypeBits, required)
            ?? (staging ? throw new GpuException("no host-visible memory type") : FindMemoryType(req.MemoryTypeBits, MemoryPropertyFlags.None))
            ?? throw new GpuException("no usable memory type");
        var alloc = new MemoryAllocateInfo
        {
            SType = StructureType.MemoryAllocateInfo,
            AllocationSize = req.Size,
            MemoryTypeIndex = type,
        };
        DeviceMemory memory;
        var r = Vk.AllocateMemory(Device, &alloc, null, &memory);
        if (r != Result.Success)
        {
            Vk.DestroyBuffer(Device, buffer, null);
            Check(r, $"vkAllocateMemory({size} bytes)");
        }
        Check(Vk.BindBufferMemory(Device, buffer, memory, 0), "vkBindBufferMemory");
        return new DeviceBuffer(this, buffer, memory, (long)size);
    }

    private uint? FindMemoryType(uint bits, MemoryPropertyFlags flags)
    {
        for (int i = 0; i < _memory.MemoryTypeCount; i++)
            if ((bits & (1u << i)) != 0 && (_memory.MemoryTypes[i].PropertyFlags & flags) == flags)
                return (uint)i;
        return null;
    }

    internal void Free(DeviceBuffer buffer)
    {
        lock (_lock)
        {
            if (_recording) _deferredFree.Add(buffer);
            else Destroy(buffer);
        }
    }

    private void Destroy(DeviceBuffer b)
    {
        Vk.DestroyBuffer(Device, b.Handle, null);
        Vk.FreeMemory(Device, b.Memory, null);
    }

    /// <summary>Queue a copy of <paramref name="data"/> into <paramref name="dst"/> at <paramref name="offset"/>.</summary>
    public void Upload(DeviceBuffer dst, ReadOnlySpan<byte> data, long offset = 0)
    {
        if (data.IsEmpty) return;
        var staging = CreateStaging(data.Length, readback: false);
        void* mapped;
        Check(Vk.MapMemory(Device, staging.Memory, 0, (ulong)staging.Size, 0, &mapped), "vkMapMemory");
        data.CopyTo(new Span<byte>(mapped, data.Length));
        Vk.UnmapMemory(Device, staging.Memory);

        lock (_lock)
        {
            BeginIfNeeded();
            var region = new BufferCopy { SrcOffset = 0, DstOffset = (ulong)offset, Size = (ulong)data.Length };
            Vk.CmdCopyBuffer(_cmd, staging.Handle, dst.Handle, 1, &region);
            Barrier();
            _deferredFree.Add(staging);
            _queued++;
        }
    }

    /// <summary>Run everything queued and copy <paramref name="dst"/>.Length bytes of <paramref name="src"/> back.</summary>
    public void Download(DeviceBuffer src, Span<byte> dst, long offset = 0)
    {
        if (dst.IsEmpty) return;
        var staging = CreateStaging(dst.Length, readback: true);
        try
        {
            lock (_lock)
            {
                BeginIfNeeded();
                var region = new BufferCopy { SrcOffset = (ulong)offset, DstOffset = 0, Size = (ulong)dst.Length };
                Vk.CmdCopyBuffer(_cmd, src.Handle, staging.Handle, 1, &region);
                var toHost = new MemoryBarrier
                {
                    SType = StructureType.MemoryBarrier,
                    SrcAccessMask = AccessFlags.TransferWriteBit,
                    DstAccessMask = AccessFlags.HostReadBit,
                };
                Vk.CmdPipelineBarrier(_cmd, PipelineStageFlags.TransferBit, PipelineStageFlags.HostBit, 0,
                    1, &toHost, 0, null, 0, null);
                SubmitAndWait();
            }
            void* mapped;
            Check(Vk.MapMemory(Device, staging.Memory, 0, (ulong)staging.Size, 0, &mapped), "vkMapMemory");
            new ReadOnlySpan<byte>(mapped, dst.Length).CopyTo(dst);
            Vk.UnmapMemory(Device, staging.Memory);
        }
        finally
        {
            Destroy(staging);
        }
    }

    //---------------------------------------------------------------------------------
    // Kernels and dispatch
    //---------------------------------------------------------------------------------

    /// <summary>The pipeline for embedded shader <paramref name="name"/> (spv/{name}.spv).</summary>
    public Kernel Kernel(string name, int bindings, int pushConstantBytes)
    {
        lock (_lock)
        {
            if (!_kernels.TryGetValue(name, out var k))
                _kernels[name] = k = new Kernel(this, name, LoadSpirv(name), bindings, pushConstantBytes);
            return k;
        }
    }

    private static byte[] LoadSpirv(string name)
    {
        using var s = typeof(VulkanDevice).Assembly.GetManifestResourceStream($"TexGen.Shaders.{name}.spv")
            ?? throw new GpuException($"shader {name}.spv is not embedded in TexGen.Core");
        var bytes = new byte[s.Length];
        s.ReadExactly(bytes);
        return bytes;
    }

    /// <summary>Queue one dispatch of <paramref name="kernel"/> over the given buffers.</summary>
    public void Dispatch<T>(Kernel kernel, uint groupsX, uint groupsY, in T pushConstants, ReadOnlySpan<DeviceBuffer> buffers)
        where T : unmanaged
    {
        if (buffers.Length != kernel.Bindings)
            throw new ArgumentException($"{kernel.Name} takes {kernel.Bindings} buffers, got {buffers.Length}");
        if (sizeof(T) != kernel.PushConstantBytes)
            throw new ArgumentException($"{kernel.Name} takes {kernel.PushConstantBytes} bytes of push constants, got {sizeof(T)}");
        if (groupsX == 0 || groupsY == 0) return;

        var infos = stackalloc DescriptorBufferInfo[buffers.Length];
        var writes = stackalloc WriteDescriptorSet[buffers.Length];
        for (int i = 0; i < buffers.Length; i++)
        {
            infos[i] = new DescriptorBufferInfo { Buffer = buffers[i].Handle, Offset = 0, Range = Vk.WholeSize };
            writes[i] = new WriteDescriptorSet
            {
                SType = StructureType.WriteDescriptorSet,
                DstBinding = (uint)i,
                DescriptorCount = 1,
                DescriptorType = DescriptorType.StorageBuffer,
                PBufferInfo = &infos[i],
            };
        }

        lock (_lock)
        {
            BeginIfNeeded();
            Vk.CmdBindPipeline(_cmd, PipelineBindPoint.Compute, kernel.Pipeline);
            _push.CmdPushDescriptorSet(_cmd, PipelineBindPoint.Compute, kernel.Layout, 0, (uint)buffers.Length, writes);
            T copy = pushConstants;
            Vk.CmdPushConstants(_cmd, kernel.Layout, ShaderStageFlags.ComputeBit, 0, (uint)sizeof(T), &copy);
            Vk.CmdDispatch(_cmd, groupsX, groupsY, 1);
            Barrier();
            if (++_queued >= MaxCommandsPerSubmit) SubmitAndWait();
        }
    }

    /// <summary>
    /// Split <paramref name="groups"/> workgroups into a 2D grid no wider than the device
    /// allows. Shaders recover the flat index as y * (groupsX * localSize) + x.
    /// </summary>
    public (uint X, uint Y) Grid(long groups)
    {
        if (groups <= MaxGroupsX) return ((uint)Math.Max(1, groups), 1);
        uint y = (uint)((groups + MaxGroupsX - 1) / MaxGroupsX);
        return (MaxGroupsX, y);
    }

    /// <summary>
    /// Blocks the BC6H/BC7 encoders take per submission. A driver resets a GPU that is busy
    /// with one submission for about two seconds, and some (RADV for one) then report
    /// success with garbage in the output, so the long encoders go in batches and wait for
    /// each, as DirectXTex does. A multiple of 4 (4 blocks per group). At this size a
    /// two-compute-unit iGPU spends some tens of milliseconds on a batch.
    /// </summary>
    public const int EncodeBatchBlocks = 4096;

    /// <summary>Run everything queued and wait for it.</summary>
    public void Flush()
    {
        lock (_lock)
            if (_recording) SubmitAndWait();
    }

    private void BeginIfNeeded()
    {
        if (_lost) throw new GpuException($"the Vulkan device {Adapter.Name} was lost");
        if (_recording) return;
        var begin = new CommandBufferBeginInfo
        {
            SType = StructureType.CommandBufferBeginInfo,
            Flags = CommandBufferUsageFlags.OneTimeSubmitBit,
        };
        Check(Vk.BeginCommandBuffer(_cmd, &begin), "vkBeginCommandBuffer");
        _recording = true;
        _queued = 0;
    }

    private void Barrier()
    {
        var barrier = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.ShaderWriteBit | AccessFlags.TransferWriteBit,
            DstAccessMask = AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit | AccessFlags.TransferReadBit | AccessFlags.TransferWriteBit,
        };
        var stages = PipelineStageFlags.ComputeShaderBit | PipelineStageFlags.TransferBit;
        Vk.CmdPipelineBarrier(_cmd, stages, stages, 0, 1, &barrier, 0, null, 0, null);
    }

    private void SubmitAndWait()
    {
        Check(Vk.EndCommandBuffer(_cmd), "vkEndCommandBuffer");
        _recording = false;
        try
        {
            var cmd = _cmd;
            var submit = new SubmitInfo
            {
                SType = StructureType.SubmitInfo,
                CommandBufferCount = 1,
                PCommandBuffers = &cmd,
            };
            Check(Vk.QueueSubmit(_queue, 1, &submit, _fence), "vkQueueSubmit");
            var fence = _fence;
            var r = Vk.WaitForFences(Device, 1, &fence, true, FenceTimeoutNs);
            if (r == Result.Timeout) Lose("timed out waiting for the GPU");
            Check(r, "vkWaitForFences");
            Check(Vk.ResetFences(Device, 1, &fence), "vkResetFences");
            Check(Vk.ResetCommandBuffer(_cmd, 0), "vkResetCommandBuffer");
        }
        finally
        {
            if (!_lost)
            {
                foreach (var b in _deferredFree) Destroy(b);
                _deferredFree.Clear();
            }
        }
    }

    private void Lose(string why)
    {
        _lost = true;
        throw new GpuException($"{Adapter.Name}: {why}");
    }

    internal void Check(Result r, string what)
    {
        if (r == Result.Success) return;
        if (r == Result.ErrorDeviceLost) Lose($"{what} reported the device lost");
        throw new GpuException($"{what} failed: {r}");
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (!_lost)
            {
                if (_recording)
                {
                    try { SubmitAndWait(); } catch (GpuException) { }
                }
                Vk.DeviceWaitIdle(Device);
            }
            foreach (var b in _deferredFree) Destroy(b);
            _deferredFree.Clear();
            foreach (var k in _kernels.Values) k.Destroy();
            _kernels.Clear();
            Vk.DestroyFence(Device, _fence, null);
            Vk.DestroyCommandPool(Device, _pool, null);
            Vk.DestroyDevice(Device, null);
            Vk.DestroyInstance(_instance, null);
            _push.Dispose();
            Vk.Dispose();
        }
    }
}

/// <summary>A storage buffer in device memory.</summary>
internal sealed class DeviceBuffer : IDisposable
{
    private readonly VulkanDevice _device;
    private int _disposed;
    internal VkBufferHandle Handle { get; }
    internal DeviceMemory Memory { get; }
    public long Size { get; }

    internal DeviceBuffer(VulkanDevice device, VkBufferHandle handle, DeviceMemory memory, long size)
    {
        _device = device;
        Handle = handle;
        Memory = memory;
        Size = size;
    }

    public void Upload<T>(ReadOnlySpan<T> data, long offset = 0) where T : unmanaged =>
        _device.Upload(this, MemoryMarshal.AsBytes(data), offset);

    public void Download<T>(Span<T> data, long offset = 0) where T : unmanaged =>
        _device.Download(this, MemoryMarshal.AsBytes(data), offset);

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0) _device.Free(this);
    }
}

/// <summary>A compute pipeline with N storage-buffer bindings and a push-constant block.</summary>
internal sealed unsafe class Kernel
{
    private readonly VulkanDevice _device;
    public string Name { get; }
    public int Bindings { get; }
    public int PushConstantBytes { get; }
    internal Pipeline Pipeline { get; }
    internal PipelineLayout Layout { get; }
    private readonly DescriptorSetLayout _setLayout;

    internal Kernel(VulkanDevice device, string name, byte[] spirv, int bindings, int pushConstantBytes)
    {
        _device = device;
        Name = name;
        Bindings = bindings;
        PushConstantBytes = pushConstantBytes;
        var vk = device.Vk;
        var dev = device.Device;

        var binds = stackalloc DescriptorSetLayoutBinding[bindings];
        for (int i = 0; i < bindings; i++)
            binds[i] = new DescriptorSetLayoutBinding
            {
                Binding = (uint)i,
                DescriptorType = DescriptorType.StorageBuffer,
                DescriptorCount = 1,
                StageFlags = ShaderStageFlags.ComputeBit,
            };
        var setInfo = new DescriptorSetLayoutCreateInfo
        {
            SType = StructureType.DescriptorSetLayoutCreateInfo,
            Flags = DescriptorSetLayoutCreateFlags.PushDescriptorBitKhr,
            BindingCount = (uint)bindings,
            PBindings = binds,
        };
        device.Check(vk.CreateDescriptorSetLayout(dev, &setInfo, null, out _setLayout), "vkCreateDescriptorSetLayout");

        var range = new PushConstantRange { StageFlags = ShaderStageFlags.ComputeBit, Offset = 0, Size = (uint)pushConstantBytes };
        var setLayout = _setLayout;
        var layoutInfo = new PipelineLayoutCreateInfo
        {
            SType = StructureType.PipelineLayoutCreateInfo,
            SetLayoutCount = 1,
            PSetLayouts = &setLayout,
            PushConstantRangeCount = pushConstantBytes > 0 ? 1u : 0u,
            PPushConstantRanges = &range,
        };
        device.Check(vk.CreatePipelineLayout(dev, &layoutInfo, null, out var layout), "vkCreatePipelineLayout");
        Layout = layout;

        ShaderModule module;
        fixed (byte* code = spirv)
        {
            var moduleInfo = new ShaderModuleCreateInfo
            {
                SType = StructureType.ShaderModuleCreateInfo,
                CodeSize = (nuint)spirv.Length,
                PCode = (uint*)code,
            };
            device.Check(vk.CreateShaderModule(dev, &moduleInfo, null, &module), $"vkCreateShaderModule({name})");
        }

        var entry = (byte*)SilkMarshal.StringToPtr("main");
        try
        {
            var pipelineInfo = new ComputePipelineCreateInfo
            {
                SType = StructureType.ComputePipelineCreateInfo,
                Stage = new PipelineShaderStageCreateInfo
                {
                    SType = StructureType.PipelineShaderStageCreateInfo,
                    Stage = ShaderStageFlags.ComputeBit,
                    Module = module,
                    PName = entry,
                },
                Layout = layout,
            };
            Pipeline pipeline;
            device.Check(vk.CreateComputePipelines(dev, default, 1, &pipelineInfo, null, &pipeline), $"vkCreateComputePipelines({name})");
            Pipeline = pipeline;
        }
        finally
        {
            SilkMarshal.Free((nint)entry);
            vk.DestroyShaderModule(dev, module, null);
        }
    }

    internal void Destroy()
    {
        var vk = _device.Vk;
        vk.DestroyPipeline(_device.Device, Pipeline, null);
        vk.DestroyPipelineLayout(_device.Device, Layout, null);
        vk.DestroyDescriptorSetLayout(_device.Device, _setLayout, null);
    }
}
