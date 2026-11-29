// bc6h_common.glsl
//
// Shared declarations for the BC6H compute shaders, a port of the former ILGPU
// Bc6hEncoder kernels (themselves a port of DirectXTex BC6HEncode.hlsl).
// Included by bc6h_try_mode_g10.comp, bc6h_try_mode_le10.comp, bc6h_encode_block.comp.
// The including file supplies #version 450 and layout(local_size_x = 64) in;.
//
// Float notes: every multiply-add chain that the reference evaluates as separate IEEE
// operations (Dot, Lum) is computed into a `precise` variable so the driver cannot
// fuse it into an FMA and change rounding. Texel loads use an explicit NaN-propagating
// max(x, 0) that maps -0.0 to +0.0, exactly like .NET MathF.Max(x, 0f).

#ifndef BC6H_COMMON_GLSL
#define BC6H_COMMON_GLSL

// Same member order as the C# Bc6hParams struct.
layout(push_constant) uniform Params {
    uint TexWidth;
    uint TexHeight;
    uint NumBlockX;
    uint Format;
    uint ModeId;
    uint StartBlockId;
    uint NumTotalBlocks;
} p;

layout(std430, set = 0, binding = 0) readonly buffer Input { vec4 input_[]; };
layout(std430, set = 0, binding = 1) buffer InBuf { uvec4 inBuf[]; };
layout(std430, set = 0, binding = 2) buffer OutBuf { uvec4 outBuf[]; };
layout(std430, set = 0, binding = 3) readonly buffer Tables { uint tbl[]; };

const uint SignedF16 = 96u;   // DXGI_FORMAT_BC6H_SF16
const uint UnsignedF16 = 95u; // DXGI_FORMAT_BC6H_UF16

const float LumR = 0.2126;
const float LumG = 0.7152;
const float LumB = 0.0722;

const float FLT_MAX_ = 3.40282347e+38;   // float.MaxValue
const float FLT_MIN_ = -3.40282347e+38;  // float.MinValue
const int INT_MAX_ = 2147483647;
const int INT_MIN_ = -2147483647 - 1;

struct SharedData {
    vec3 Pixel;
    ivec3 PixelPh;
    vec3 PixelHr;
    float PixelLum;
    float Error;
    uint BestMode;
    uint BestPartition;
    ivec3 EndPointLow;
    ivec3 EndPointHigh;
    float EndPointLumLow;
    float EndPointLumHigh;
    uint ScratchX; // index-bit accumulator in EncodeBlock
    uint ScratchY;
};

// HLSL int2x3 / WGSL mat2x3i: an endpoint pair.
struct Ep {
    ivec3 Lo;
    ivec3 Hi;
};

shared SharedData sh[64];

void groupBarrier() {
    groupMemoryBarrier();
    barrier();
}

//---------------------------------------------------------------------------------
// Constant tables (offsets identical to Bc6hEncoder.Tables)
//---------------------------------------------------------------------------------

const uint OffModeMemory = 0u;
const uint OffTransformed = OffModeMemory + 14u;
const uint OffPrec = OffTransformed + 14u;     // 56
const uint OffSectionBit = OffPrec + 56u;      // 32
const uint OffFixUp = OffSectionBit + 32u;     // 32
const uint OffStep1 = OffFixUp + 32u;          // 64
const uint OffStep2 = OffStep1 + 64u;          // 64
const uint OffWeight3 = OffStep2 + 64u;        // 8
const uint OffWeight4 = OffWeight3 + 8u;       // 16
const uint OffPack = OffWeight4 + 16u;         // 14 * 82
const uint PackStride = 82u;

uint TbModeMemory(uint i) { return tbl[OffModeMemory + i]; }
uint TbTransformed(uint i) { return tbl[OffTransformed + i]; }
uint TbPrec(uint i) { return tbl[OffPrec + i]; }
uint TbSectionBit(uint i) { return tbl[OffSectionBit + i]; }
uint TbFixUp(uint i) { return tbl[OffFixUp + i]; }
uint TbStep1(uint i) { return tbl[OffStep1 + i]; }
uint TbStep2(uint i) { return tbl[OffStep2 + i]; }
int TbWeight3(uint i) { return int(tbl[OffWeight3 + i]); }
int TbWeight4(uint i) { return int(tbl[OffWeight4 + i]); }
uint TbPack(uint i) { return tbl[OffPack + i]; }

//---------------------------------------------------------------------------------
// Half-float helpers (literal ports of the C# integer routines)
//---------------------------------------------------------------------------------

// HLSL f32tof16: round toward zero; finite overflow -> max finite half.
uint F32ToF16(float f) {
    uint x = floatBitsToUint(f);
    uint sgn = (x >> 16) & 0x8000u;
    uint av = x & 0x7FFFFFFFu;
    if (av >= 0x7F800000u) return sgn | (av > 0x7F800000u ? 0x7FFFu : 0x7C00u);
    int e = int(av >> 23) - 127;
    if (e > 15) return sgn | 0x7BFFu;
    if (e >= -14) return sgn | (uint(e + 15) << 10) | ((av & 0x7FFFFFu) >> 13);
    int shift = -1 - e;
    if (shift > 24) return sgn;
    uint mant = (av & 0x7FFFFFu) | 0x800000u;
    return sgn | (mant >> uint(shift));
}

// HLSL f16tof32 of the low 16 bits.
float F16ToF32(uint x) {
    uint h = x & 0xFFFFu;
    uint sgn = (h & 0x8000u) << 16;
    uint e = (h >> 10) & 0x1Fu;
    uint m = h & 0x3FFu;
    if (e == 0u) {
        float v = float(m) * 5.9604644775390625e-8; // m * 2^-24, exact
        return sgn != 0u ? -v : v;
    }
    if (e == 31u) return uintBitsToFloat(sgn | 0x7F800000u | (m << 13));
    return uintBitsToFloat(sgn | ((e + 112u) << 23) | (m << 13));
}

float Dot3(vec3 a, vec3 b) {
    precise float r = a.x * b.x + a.y * b.y + a.z * b.z;
    return r;
}

float Lum(vec3 c) {
    precise float r = c.x * LumR + c.y * LumG + c.z * LumB;
    return r;
}

vec3 ToF(ivec3 v) { return vec3(float(v.x), float(v.y), float(v.z)); }

// MathF.Max(x, 0f): NaN propagates, -0.0 becomes +0.0.
float MaxZero(float x) {
    if (x != x) return x;
    return x > 0.0 ? x : 0.0;
}

//---------------------------------------------------------------------------------
// Quantization
//---------------------------------------------------------------------------------

int StartQuantizeH(uint h, uint format) {
    if (format == UnsignedF16) return int((h << 6) / 31u);
    if (h < 0x8000u) return h == 0x7BFFu ? 0x7FFF : int((h << 5) / 31u);
    return -int(((h & 0x7FFFu) << 5) / 31u);
}

ivec3 StartQuantizeV(vec3 px, uint format) {
    return ivec3(StartQuantizeH(F32ToF16(px.x), format),
                 StartQuantizeH(F32ToF16(px.y), format),
                 StartQuantizeH(F32ToF16(px.z), format));
}

vec3 HalfRound(vec3 px) {
    return vec3(F16ToF32(F32ToF16(px.x)), F16ToF32(F32ToF16(px.y)), F16ToF32(F32ToF16(px.z)));
}

int QuantizeI(int ep, uint prec, uint format) {
    if (format == UnsignedF16) {
        if (prec >= 15u) return ep;
        if (ep == 0) return ep;
        return ep == 0xFFFF ? (1 << int(prec)) - 1 : (ep << int(prec)) >> 16;
    }
    if (prec >= 16u) return ep;
    if (ep == 0) return ep;
    int h = (1 << int(prec - 1u)) - 1;
    if (ep >= 0) return ep == 0x7FFF ? h : (ep << int(prec - 1u)) >> 15;
    return -ep == 0x7FFF ? -h : -(((-ep) << int(prec - 1u)) >> 15);
}

ivec3 QuantizeV(ivec3 ep, uint prec, uint format) {
    return ivec3(QuantizeI(ep.x, prec, format), QuantizeI(ep.y, prec, format), QuantizeI(ep.z, prec, format));
}

Ep QuantizeEp(Ep ep, uint prec, uint format) {
    return Ep(QuantizeV(ep.Lo, prec, format), QuantizeV(ep.Hi, prec, format));
}

// 1 << (prec - 1) for a delta channel.
int HalfOf(uint prec) { return 1 << int(prec - 1u); }

// Is a transformed delta out of range for its precision?
bool BadComponent(int e, int h) { return e >= 0 ? e >= h : -e > h; }

// Clamp a transformed delta into range (finish_quantize's select chain).
int ClampDeltaI(int e, int h, uint prec) {
    return e >= 0 ? (e >= h ? h - 1 : e) : (-e > h ? h : (e & ((1 << int(prec)) - 1)));
}

ivec3 ClampDeltaV(ivec3 e, uint py, uint pz, uint pw) {
    return ivec3(ClampDeltaI(e.x, HalfOf(py), py), ClampDeltaI(e.y, HalfOf(pz), pz), ClampDeltaI(e.z, HalfOf(pw), pw));
}

bool BadDelta(ivec3 e, uint py, uint pz, uint pw) {
    return BadComponent(e.x, HalfOf(py)) || BadComponent(e.y, HalfOf(pz)) || BadComponent(e.z, HalfOf(pw));
}

// HLSL finish_quantize_0 / finish_quantize: bad = 1 if unrepresentable.
Ep FinishQuantize0(Ep ep, uint mode, out int bad) {
    uint px = TbPrec(mode * 4u), py = TbPrec(mode * 4u + 1u);
    uint pz = TbPrec(mode * 4u + 2u), pw = TbPrec(mode * 4u + 3u);
    int m = (1 << int(px)) - 1;
    if (TbTransformed(mode) != 0u) {
        bad = BadDelta(ep.Hi, py, pz, pw) ? 1 : 0;
        return Ep(ep.Lo & m, ClampDeltaV(ep.Hi, py, pz, pw));
    }
    bad = 0;
    return Ep(ep.Lo & m, ep.Hi & m);
}

// HLSL finish_quantize_1 (second region: both endpoints are deltas).
Ep FinishQuantize1(Ep ep, uint mode, out int bad) {
    uint px = TbPrec(mode * 4u), py = TbPrec(mode * 4u + 1u);
    uint pz = TbPrec(mode * 4u + 2u), pw = TbPrec(mode * 4u + 3u);
    if (TbTransformed(mode) != 0u) {
        bad = (BadDelta(ep.Lo, py, pz, pw) || BadDelta(ep.Hi, py, pz, pw)) ? 1 : 0;
        return Ep(ClampDeltaV(ep.Lo, py, pz, pw), ClampDeltaV(ep.Hi, py, pz, pw));
    }
    bad = 0;
    int m = (1 << int(px)) - 1;
    return Ep(ep.Lo & m, ep.Hi & m);
}

//---------------------------------------------------------------------------------
// Unquantization
//---------------------------------------------------------------------------------

int SignExtendI(uint prec, int c) {
    int pp = 1 << int(prec - 1u);
    return (c & pp) != 0 ? (c & (pp - 1)) - pp : c;
}

ivec3 SignExtendV(uint px, uint py, uint pz, ivec3 c) {
    return ivec3(SignExtendI(px, c.x), SignExtendI(py, c.y), SignExtendI(pz, c.z));
}

Ep StartUnquantizeOne(Ep ep, uint mode, uint format) {
    uint px = TbPrec(mode * 4u), py = TbPrec(mode * 4u + 1u);
    uint pz = TbPrec(mode * 4u + 2u), pw = TbPrec(mode * 4u + 3u);
    bool transformed = TbTransformed(mode) != 0u;
    if (format == SignedF16) ep.Lo = SignExtendV(px, px, px, ep.Lo);
    if (format == SignedF16 || transformed) ep.Hi = SignExtendV(py, pz, pw, ep.Hi);
    if (transformed) ep.Hi = ep.Hi + ep.Lo;
    return ep;
}

int UnquantizeI(int c, uint prec, uint format) {
    if (format == UnsignedF16) {
        if (prec < 15u && c != 0)
            return c == (1 << int(prec)) - 1 ? 0xFFFF : ((c << 16) + 0x8000) >> int(prec);
        return c;
    }
    if (prec < 16u) {
        bool s = c < 0;
        int a = s ? -c : c;
        if (a != 0)
            a = a >= (1 << int(prec - 1u)) - 1 ? 0x7FFF : ((a << 15) + 0x4000) >> int(prec - 1u);
        c = s ? -a : a;
    }
    return c;
}

ivec3 UnquantizeV(ivec3 c, uint prec, uint format) {
    return ivec3(UnquantizeI(c.x, prec, format), UnquantizeI(c.y, prec, format), UnquantizeI(c.z, prec, format));
}

Ep UnquantizeEp(Ep ep, uint prec, uint format) {
    return Ep(UnquantizeV(ep.Lo, prec, format), UnquantizeV(ep.Hi, prec, format));
}

uint FinishUnquantize(int color, uint format) {
    if (format == UnsignedF16) return uint((color * 31) >> 6);
    color = color < 0 ? -((-color * 31) >> 5) : (color * 31) >> 5;
    return uint(color < 0 ? ((-color) | 0x8000) : color);
}

// generate_palette_unquantized8/16 followed by half2float.
vec3 PaletteColor(ivec3 low, ivec3 high, int w, uint format) {
    int iw = 64 - w;
    return vec3(
        F16ToF32(FinishUnquantize((low.x * iw + high.x * w + 32) >> 6, format)),
        F16ToF32(FinishUnquantize((low.y * iw + high.y * w + 32) >> 6, format)),
        F16ToF32(FinishUnquantize((low.z * iw + high.z * w + 32) >> 6, format)));
}

//---------------------------------------------------------------------------------
// Shared helpers
//---------------------------------------------------------------------------------

// Edge-clamped texel load with the encoder's max(pixel, 0) input clamp.
vec3 LoadPixel(uint blockID, uint threadInBlock) {
    uint blockY = blockID / p.NumBlockX;
    uint blockX = blockID - blockY * p.NumBlockX;
    uint x = min(blockX * 4u + threadInBlock % 4u, p.TexWidth - 1u);
    uint y = min(blockY * 4u + threadInBlock / 4u, p.TexHeight - 1u);
    vec4 t = input_[y * p.TexWidth + x];
    return vec3(MaxZero(t.x), MaxZero(t.y), MaxZero(t.z));
}

// One step of the min/max-luminance endpoint reduction.
void ReduceEndpoints(int gi, int stride) {
    if (sh[gi].EndPointLumLow > sh[gi + stride].EndPointLumLow) {
        sh[gi].EndPointLow = sh[gi + stride].EndPointLow;
        sh[gi].EndPointLumLow = sh[gi + stride].EndPointLumLow;
    }
    if (sh[gi].EndPointLumHigh < sh[gi + stride].EndPointLumHigh) {
        sh[gi].EndPointHigh = sh[gi + stride].EndPointHigh;
        sh[gi].EndPointLumHigh = sh[gi + stride].EndPointLumHigh;
    }
}

// One step of the min-error reduction.
void ReduceError(int gi, int stride) {
    if (sh[gi].Error > sh[gi + stride].Error) {
        sh[gi].Error = sh[gi + stride].Error;
        sh[gi].BestMode = sh[gi + stride].BestMode;
        sh[gi].BestPartition = sh[gi + stride].BestPartition;
    }
}

// compute_index's endpoint-order fixup: swap so the fix-up pixel's index has a 0 MSB.
Ep OrderEndpoints(Ep ep, ivec3 fixupPixel) {
    vec3 span = ToF(ep.Hi - ep.Lo);
    float spanNormSqr = Dot3(span, span);
    float dotProduct = Dot3(span, ToF(fixupPixel - ep.Lo));
    if (spanNormSqr > 0.0 && dotProduct >= 0.0 && uint(dotProduct * 63.49999 / spanNormSqr) > 32u)
        return Ep(ep.Hi, ep.Lo);
    return ep;
}

// Palette index of a pixel along an endpoint span (aStep1 = 3-bit, aStep2 = 4-bit).
uint ProjectIndex(float spanNormSqr, float dotProduct, bool fourBit) {
    uint index = 0u;
    if (spanNormSqr > 0.0 && dotProduct > 0.0) {
        uint stp = dotProduct < spanNormSqr ? uint(dotProduct * 63.49999 / spanNormSqr) : 63u;
        index = fourBit ? TbStep2(stp) : TbStep1(stp);
    }
    return index;
}

#endif
