//
//  Shaders.metal — VFXNOW
//
//  Metal port of the Metavido frame encoder (public-domain format by
//  Keijiro Takahashi). The output frame layout is bit-compatible with the
//  original Metavido decoder:
//
//  +-----+-----+  C: Color (camera image, 16:9 crop)
//  |  Z  |     |  Z: Hue-encoded depth
//  +-----+  C  |  S: Human stencil (red channel)
//  | S/M |     |  M: Burnt-in metadata barcode (blue channel)
//  +-----+-----+
//
//  "uv" below always uses the Unity convention: origin at the BOTTOM-left,
//  v pointing up. Camera textures in Metal have their origin at the top-left,
//  so the encoder maps frame uv -> image uv with an affine transform.
//

#include <metal_stdlib>
using namespace metal;

constant float2 kFrameSize = float2(1920, 1080);
constant float kDepthHueMargin  = 0.01;
constant float kDepthHuePadding = 0.01;

constexpr sampler linearSampler(filter::linear, address::clamp_to_edge);

struct VOut {
    float4 position [[position]];
    float2 uv;
};

// ---------------------------------------------------------------------------
// Shared helpers (ports of Common.hlsl)
// ---------------------------------------------------------------------------

static float3 yCbCrToSRGB(float y, float2 cbcr) {
    float b = y + cbcr.x * 1.772 - 0.886;
    float r = y + cbcr.y * 1.402 - 0.701;
    float g = y + dot(cbcr, float2(-0.3441, -0.7141)) + 0.5291;
    return float3(r, g, b);
}

static float3 hue2RGB(float hue) {
    float h = hue * 6 - 2;
    float r = abs(h - 1) - 1;
    float g = 2 - abs(h);
    float b = 2 - abs(h - 2);
    return saturate(float3(r, g, b));
}

static float3 encodeDepth(float depth, float2 range) {
    depth = (depth - range.x) / (range.y - range.x);
    depth = depth * (1 - kDepthHuePadding * 2) + kDepthHuePadding;
    depth = saturate(depth) * (1 - kDepthHueMargin * 2) + kDepthHueMargin;
    return hue2RGB(depth);
}

static float rgb2Hue(float3 c) {
    float minc = min(min(c.r, c.g), c.b);
    float maxc = max(max(c.r, c.g), c.b);
    float div = 1 / (6 * max(maxc - minc, 1e-5));
    float r = (c.g - c.b) * div;
    float g = 1.0 / 3 + (c.b - c.r) * div;
    float b = 2.0 / 3 + (c.r - c.g) * div;
    float d = mix(r, mix(g, b, float(c.g < c.b)), float(c.r < max(c.g, c.b)));
    return fract(d + 1 - kDepthHuePadding / 2) + kDepthHuePadding / 2;
}

static float decodeDepth(float3 rgb, float2 range) {
    float depth = rgb2Hue(rgb);
    depth = (depth - kDepthHueMargin ) / (1 - kDepthHueMargin  * 2);
    depth = (depth - kDepthHuePadding) / (1 - kDepthHuePadding * 2);
    return mix(range.x, range.y, depth);
}

// Full frame <-> plane UV remapping
static float2 uvFullToStencil(float2 uv) { return uv * 2; }
static float2 uvFullToDepth(float2 uv)   { uv *= 2; uv.y -= 1; return uv; }
static float2 uvFullToColor(float2 uv)   { uv.x = uv.x * 2 - 1; return uv; }
static float2 uvStencilToFull(float2 uv) { return uv * 0.5; }
static float2 uvDepthToFull(float2 uv)   { return uv * 0.5 + float2(0, 0.5); }
static float2 uvColorToFull(float2 uv)   { uv.x = mix(0.5, 1.0, uv.x); return uv; }


// Manual bilinear fetch (32-bit float textures aren't filterable on every GPU)
static float sampleFloat(texture2d<float> t, float2 uv) {
    int2 size = int2(t.get_width(), t.get_height());
    float2 p = uv * float2(size) - 0.5;
    float2 f = fract(p);
    int2 i = int2(floor(p));
    int2 hi = size - 1;
    float a = t.read(uint2(clamp(i,              int2(0), hi))).r;
    float b = t.read(uint2(clamp(i + int2(1, 0), int2(0), hi))).r;
    float c = t.read(uint2(clamp(i + int2(0, 1), int2(0), hi))).r;
    float d = t.read(uint2(clamp(i + int2(1, 1), int2(0), hi))).r;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// ---------------------------------------------------------------------------
// Encoder pass: camera + depth + stencil + metadata -> 1920x1080 frame
// ---------------------------------------------------------------------------

struct EncoderParams {
    float2 depthRange;
    float2 padding;
    float4 row0;   // affine map: frame uv (top-left origin) -> camera image uv
    float4 row1;   // (handles crop, front/back orientation and zoom)
};

vertex VOut encoderVertex(uint vid [[vertex_id]]) {
    // Single triangle covering the whole target
    float2 p = float2((vid << 1) & 2, vid & 2);
    VOut o;
    o.position = float4(p * 2 - 1, 0, 1);
    o.uv = p; // v up (clip-space y up)
    return o;
}

static bool encodeMetadata(float2 uv, constant float *metadata) {
    uint2 tc = uint2(uv * kFrameSize) / 8;
    if (tc.x >= 12 || tc.y >= 32) return false;
    return (as_type<uint>(metadata[tc.x]) >> tc.y) & 1;
}

static float2 imageUV(float2 uv, constant EncoderParams &p) {
    float3 q = float3(uv.x, 1 - uv.y, 1);
    return float2(dot(p.row0.xyz, q), dot(p.row1.xyz, q));
}

static float3 mux(float2 uv, float m, float3 c, float3 z, float s) {
    return uv.x > 0.5 ? c : (uv.y > 0.5 ? z : float3(s, 0, m));
}

fragment float4 encoderFragment(VOut in [[stage_in]],
                                texture2d<float> textureY    [[texture(0)]],
                                texture2d<float> textureCbCr [[texture(1)]],
                                texture2d<float> depthTex    [[texture(2)]],
                                texture2d<float> stencilTex  [[texture(3)]],
                                constant EncoderParams &p    [[buffer(0)]],
                                constant float *metadata     [[buffer(1)]]) {
    float2 uv = in.uv;

    // Metadata barcode
    float m = encodeMetadata(uv, metadata) ? 1.0 : 0.0;

    // Color
    float2 uv_c = imageUV(uvFullToColor(uv), p);
    float y = textureY.sample(linearSampler, uv_c).r;
    float2 cbcr = textureCbCr.sample(linearSampler, uv_c).rg;
    float3 c = yCbCrToSRGB(y, cbcr);

    // Hue-encoded depth (LiDAR or TrueDepth, meters). Holes/NaN -> 0.
    float depth = sampleFloat(depthTex, imageUV(uvFullToDepth(uv), p));
    depth = (depth > 0 && depth < 1000) ? depth : 0;
    float3 z = encodeDepth(depth, p.depthRange);

    // Human stencil
    float s = stencilTex.sample(linearSampler, imageUV(uvFullToStencil(uv), p)).r;

    return float4(saturate(mux(uv, m, c, z, s)), 1);
}

// ---------------------------------------------------------------------------
// Import encoder pass: existing footage + AI depth (Depth Anything V2)
// ---------------------------------------------------------------------------

struct ImportParams {
    float2 depthRange;  // near, far (meters)
    float2 dispRange;   // min/max of the model output for this frame
    float4 options;     // x: invert (1 = model output is "bright = far")
};

static float2 flipV(float2 uv) { return float2(uv.x, 1 - uv.y); }

fragment float4 importEncoderFragment(VOut in [[stage_in]],
                                      texture2d<float> colorTex   [[texture(0)]],
                                      texture2d<float> dispTex    [[texture(1)]],
                                      texture2d<float> stencilTex [[texture(2)]],
                                      constant ImportParams &p    [[buffer(0)]],
                                      constant float *metadata    [[buffer(1)]]) {
    float2 uv = in.uv;

    float m = encodeMetadata(uv, metadata) ? 1.0 : 0.0;

    // Color: the source frame, already cropped to 16:9
    float3 c = colorTex.sample(linearSampler, flipV(uvFullToColor(uv))).rgb;

    // Depth Anything outputs relative inverse depth (disparity, bright = near).
    // Normalize it, then map to metric-ish depth between near and far.
    float raw = sampleFloat(dispTex, flipV(uvFullToDepth(uv)));
    float d = saturate((raw - p.dispRange.x) / max(p.dispRange.y - p.dispRange.x, 1e-6));
    if (p.options.x > 0.5) d = 1 - d;
    float depth = 1 / mix(1 / p.depthRange.y, 1 / p.depthRange.x, d);
    float3 z = encodeDepth(depth, p.depthRange);

    // Person segmentation (Vision)
    float s = stencilTex.sample(linearSampler, flipV(uvFullToStencil(uv))).r;

    return float4(saturate(mux(uv, m, c, z, s)), 1);
}

// ---------------------------------------------------------------------------
// Monitor pass: decodes the encoded frame back for the on-screen preview,
// so what you see is exactly what's being recorded.
// ---------------------------------------------------------------------------

struct MonitorParams {
    float2 scale;
    float2 depthRange;
};

vertex VOut monitorVertex(uint vid [[vertex_id]],
                          constant MonitorParams &p [[buffer(0)]]) {
    float2 uv = float2(vid & 1, vid >> 1);
    VOut o;
    o.position = float4((uv * 2 - 1) * p.scale, 0, 1);
    o.uv = uv;
    return o;
}

static float4 sampleEncoded(texture2d<float> t, float2 uv) {
    return t.sample(linearSampler, float2(uv.x, 1 - uv.y));
}

fragment float4 monitorFragment(VOut in [[stage_in]],
                                texture2d<float> encoded  [[texture(0)]],
                                constant MonitorParams &p [[buffer(0)]]) {
    float2 uv = in.uv;

    float3 color = sampleEncoded(encoded, uvColorToFull(uv)).rgb;
    float depth  = decodeDepth(sampleEncoded(encoded, uvDepthToFull(uv)).rgb, p.depthRange);
    float stencil = sampleEncoded(encoded, uvStencilToFull(uv)).r;

    // Out-of-range masks (near / far)
    float dNear = 1 - smoothstep(0.0, 0.1, depth - p.depthRange.x);
    float dFar  = smoothstep(-0.1, 0.0, depth - p.depthRange.y);
    float dSafe = 1 - max(dNear, dFar);

    // Diagonal zebra for out-of-range areas
    float zebra = fract(dot(uv * float2(16, 9), float2(1.2))) < 0.25 ? 1.0 : 0.0;

    // Depth contour lines every 25 cm
    float dc = depth * 4;
    float contour = min(fract(dc), fract(1 - dc)) / max(fwidth(dc), 1e-4);
    contour = 1 - saturate(contour * 0.6);

    float overlay = max(dSafe * contour, max(dNear, dFar) * zebra);

    // Stencil edge
    float se = stencil * 2 - 1;
    float edge = saturate(1 - 0.25 * abs(se / max(fwidth(se), 1e-4)));

    float3 rgb = color;
    rgb = mix(rgb, float3(0.0, 0.52, 1.0), 0.6 * overlay);
    rgb = mix(rgb, float3(1.0, 0.82, 0.2), edge);
    return float4(rgb, 1);
}
