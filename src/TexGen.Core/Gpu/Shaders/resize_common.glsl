// Box-filter resize / mip downsample (port of the former ILGPU ImageKernels, from
// texconv-js resize.wgsl). One thread per destination texel, 8x8 groups.
layout(local_size_x = 8, local_size_y = 8) in;

layout(push_constant) uniform Params
{
    int SrcW, SrcH, DstW, DstH;
    int Srgb; // 1 = average in linear light (RGBA8 path only)
} p;

// Source footprint [x0,x1) x [y0,y1) of destination texel (x, y). Products fit in 32 bits
// for any texture up to 65535 on a side.
void footprint(uint x, uint y, out uint x0, out uint x1, out uint y0, out uint y1)
{
    uint sw = uint(p.SrcW), sh = uint(p.SrcH), dw = uint(p.DstW), dh = uint(p.DstH);
    x0 = x * sw / dw;
    y0 = y * sh / dh;
    x1 = (x + 1u) * sw / dw;
    y1 = (y + 1u) * sh / dh;
    x1 = min(max(x1, x0 + 1u), sw);
    y1 = min(max(y1, y0 + 1u), sh);
}
