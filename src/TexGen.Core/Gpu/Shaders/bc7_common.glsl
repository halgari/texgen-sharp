// bc7_common.glsl
// Shared declarations for the BC7 compute passes, ported from the former ILGPU Bc7Encoder kernels.
// The including .comp must have declared #version 450 and local_size_x = 64.

layout(push_constant) uniform Params {
    int TexWidth;
    int TexHeight;
    uint NumBlockX;
    uint Format;
    uint ModeId;
    uint StartBlockId;
    uint NumTotalBlocks;
    float AlphaWeight;
} p;

layout(std430, set = 0, binding = 0) readonly buffer Input { uint input_[]; };
layout(std430, set = 0, binding = 1) readonly buffer Tables { uint tbl[]; };
layout(std430, set = 0, binding = 2) buffer InBuf { uvec4 inBuf[]; };
layout(std430, set = 0, binding = 3) buffer OutBuf { uvec4 outBuf[]; };

// Offsets into tbl (same as the C# Off* constants).
const int OffSectionBit = 0;
const int OffSectionBit2 = OffSectionBit + 64;
const int OffFixUp = OffSectionBit2 + 64;
const int OffFixUpOrdered = OffFixUp + 256;
const int OffAWeight = OffFixUpOrdered + 256;
const int OffAStep = OffAWeight + 48;

struct Bc7Shared {
    uvec4 Pixel;
    uint Error;
    uint Mode;
    uint Part;
    uint IndexSelector;
    uint Rotation;
    uvec4 EndPointLow;
    uvec4 EndPointHigh;
    uvec4 EndPointLowQ;
    uvec4 EndPointHighQ;
};

shared Bc7Shared sh[64];

void syncGroup()
{
    memoryBarrierShared();
    barrier();
}

int dot3i(ivec4 a, ivec4 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
int dot4i(ivec4 a, ivec4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

uvec4 absDiff(uvec4 a, uvec4 b) { return max(a, b) - min(a, b); }

uint computeError(uvec4 d, float alphaWeight)
{
    // precise: C# evaluates this as separate rounded float ops; forbid fma contraction.
    precise float e = float(d.x * d.x + d.y * d.y + d.z * d.z) + alphaWeight * float(d.w * d.w);
    return uint(e);
}

uint quantize(uint c, int prec)
{
    return (((c << 8) + c) * ((1u << uint(prec)) - 1u) + 32768u) >> 16;
}

uint unquantize(uint c, int prec)
{
    uint x = c << uint(8 - prec);
    return x | (x >> uint(prec));
}

uvec4 rotateCh(uvec4 v, uint rotation)
{
    if (rotation == 1u) return uvec4(v.w, v.y, v.z, v.x);
    if (rotation == 2u) return uvec4(v.x, v.w, v.z, v.y);
    if (rotation == 3u) return uvec4(v.x, v.y, v.w, v.z);
    return v;
}

uvec4 interp(uvec4 lo, uvec4 hi, uint w)
{
    return (uvec4(64u - w) * lo + uvec4(w) * hi + uvec4(32u)) >> 6;
}

uint stepIndex(int sns, int d, uint prec)
{
    if (sns <= 0 || d <= 0) return 0u;
    if (d < sns) {
        precise float f = float(d) * 63.49999;
        precise float q = f / float(sns);
        return tbl[uint(OffAStep) + (prec * 64u + uint(q))];
    }
    return tbl[uint(OffAStep) + (prec * 64u + 63u)];
}

bool shouldSwap(int sns, int dp)
{
    if (!(sns > 0 && dp > 0)) return false;
    precise float f = float(dp) * 63.49999;
    return uint(f) > uint(32 * sns);
}

uvec4 unpackTexel(uint v)
{
    return uvec4(v & 0xFFu, (v >> 8) & 0xFFu, (v >> 16) & 0xFFu, v >> 24);
}

uvec4 loadPixel(uint baseX, uint baseY, int t)
{
    int x = min(int(baseX) + (t & 3), p.TexWidth - 1);
    int y = min(int(baseY) + (t >> 2), p.TexHeight - 1);
    return unpackTexel(input_[y * p.TexWidth + x]);
}

// compress_endpoints{mode} for one endpoint: quantizes ep in place (to its
// reconstructed value) and returns the quantized bit pattern.
uvec4 compressEndpoint(uint mode, inout uvec4 ep, uint pbit)
{
    uvec4 q;
    if (mode == 0u) {
        q = uvec4((quantize(ep.x, 5) & 0xFFFFFFFEu) | pbit, (quantize(ep.y, 5) & 0xFFFFFFFEu) | pbit,
                  (quantize(ep.z, 5) & 0xFFFFFFFEu) | pbit, 0xFFu);
        ep = uvec4(unquantize(q.x, 5), unquantize(q.y, 5), unquantize(q.z, 5), 0xFFu);
        return q << 3;
    } else if (mode == 1u) {
        q = uvec4((quantize(ep.x, 7) & 0xFFFFFFFEu) | pbit, (quantize(ep.y, 7) & 0xFFFFFFFEu) | pbit,
                  (quantize(ep.z, 7) & 0xFFFFFFFEu) | pbit, 0xFFu);
        ep = uvec4(unquantize(q.x, 7), unquantize(q.y, 7), unquantize(q.z, 7), 0xFFu);
        return q << 1;
    } else if (mode == 2u) {
        q = uvec4(quantize(ep.x, 5), quantize(ep.y, 5), quantize(ep.z, 5), 0xFFu);
        ep = uvec4(unquantize(q.x, 5), unquantize(q.y, 5), unquantize(q.z, 5), 0xFFu);
        return q << 3;
    } else if (mode == 3u) {
        q = uvec4((ep.x & 0xFFFFFFFEu) | pbit, (ep.y & 0xFFFFFFFEu) | pbit, (ep.z & 0xFFFFFFFEu) | pbit, 0xFFu);
        ep = q;
        return q;
    } else if (mode == 4u) {
        uint qa = quantize(ep.w, 6);
        q = uvec4(quantize(ep.x, 5), quantize(ep.y, 5), quantize(ep.z, 5), qa);
        ep = uvec4(unquantize(q.x, 5), unquantize(q.y, 5), unquantize(q.z, 5), unquantize(qa, 6));
        return uvec4(q.x << 3, q.y << 3, q.z << 3, qa << 2);
    } else if (mode == 5u) {
        uint a = ep.w;
        q = uvec4(quantize(ep.x, 7), quantize(ep.y, 7), quantize(ep.z, 7), a);
        ep = uvec4(unquantize(q.x, 7), unquantize(q.y, 7), unquantize(q.z, 7), a);
        return uvec4(q.x << 1, q.y << 1, q.z << 1, a);
    } else if (mode == 6u) {
        q = uvec4((ep.x & 0xFFFFFFFEu) | pbit, (ep.y & 0xFFFFFFFEu) | pbit,
                  (ep.z & 0xFFFFFFFEu) | pbit, (ep.w & 0xFFFFFFFEu) | pbit);
        ep = q;
        return q;
    }
    // 7
    q = uvec4((quantize(ep.x, 6) & 0xFFFFFFFEu) | pbit, (quantize(ep.y, 6) & 0xFFFFFFFEu) | pbit,
              (quantize(ep.z, 6) & 0xFFFFFFFEu) | pbit, (quantize(ep.w, 6) & 0xFFFFFFFEu) | pbit);
    ep = uvec4(unquantize(q.x, 6), unquantize(q.y, 6), unquantize(q.z, 6), unquantize(q.w, 6));
    return q << 2;
}

// Tree-reduce endpoint min/max over a block's 16 threads into slot threadBase.
void reduceEndpoints(int gi, int tib)
{
    for (int step = 8; step >= 1; step >>= 1) {
        if (tib < step) {
            sh[gi].EndPointLow = min(sh[gi].EndPointLow, sh[gi + step].EndPointLow);
            sh[gi].EndPointHigh = max(sh[gi].EndPointHigh, sh[gi + step].EndPointHigh);
        }
        syncGroup();
    }
}
