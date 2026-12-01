// LIGHT2: the world-space cache of the indirect light (lightcache.rs). Inserted into ambient.rs's source where it has the
// marker line, after its cbuffer `Set`, `depth` (t0), `cells` (u1) and LUMA, and only when VICTORY_LIGHT_CACHE=1 (then
// `LC` is defined, and the cbuffer's `lc_*` fields are set by lightcache::constants).
#define LC_N 32
#define LC_NC 3
#define LC_BASE 0.5
#define LC_W_FULL 1.0
#define LC_W_MAX 16.0
#define LC_PROBES (LC_N * LC_N * LC_N)
#define LC_CAP 4.0
#define LC_BIAS 0.75
#define LC_EDGE_FROM 2.0
#define LC_EDGE_SPAN 2.0
#define LC_SHOW 0.5
RWStructuredBuffer<float4> lc : register(u3);

static const float3 LC_TINT[4] = { float3(1.0, 0.1, 0.1), float3(0.1, 1.0, 0.1), float3(0.1, 0.1, 1.0), float3(0.0, 0.0, 0.0) };

float lc_tan_x() { return asfloat(lc_a.z); }
float lc_tan_y() { return lc_fwd_ty.w; }
float lc_cell(uint c) { return LC_BASE * float(1u << c); }
uint lc_cascade_base(uint c) { return 2 * CELLS + c * LC_PROBES * 4; }
int4 lc_origin(uint c) { return c == 0 ? lc_org0 : (c == 1 ? lc_org1 : lc_org2); }
// (LC_N is a power of two: the mask is the positive remainder, for negative numbers too.)
int3 lc_posmod(int3 v) { return v & (LC_N - 1); }
// NaN or infinity, by the bits (the compiler may take isnan out).
bool lc_bad(float3 v) { return any((asuint(v) & 0x7fffffffu) >= 0x7f800000u); }
int lc_sext8(uint v) { return int(v << 24) >> 24; }

// The world point of a texel, in metres from the rebase point (the camera's depth: a + b / z), and its distance
// along the view (1e9 where there is no surface: the sky, an invalid depth).
float3 lc_world(int2 p, float2 size, out float z) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float den = d - lc_right_za.w;
    z = abs(den) > 1e-9 ? lc_eye_zb.w / den : 1e9;
    z = (z > 0.0 && z < 1e8) ? z : 1e9;
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float3 ray = lc_fwd_ty.xyz + ndc.x * lc_tan_x() * lc_right_za.xyz + ndc.y * lc_tan_y() * lc_up_tx.xyz;
    return lc_eye_zb.xyz + min(z, 1e5) * ray;
}

// A probe's light for a surface facing n: the mean plus the first-order term (as the screen-space estimate has it).
float3 lc_eval(float4 s0, float4 s1, float4 s2, float4 s3, float3 n) {
    float3 mean = s0.yzw;
    float3 om = s1.xyz;
    float3 mr = float3(s1.w, s2.x, s2.y), mg = float3(s2.z, s2.w, s3.x), mb = s3.yzw;
    float3 cov = float3(dot(mr - mean.r * om, n), dot(mg - mean.g * om, n), dot(mb - mean.b * om, n));
    return clamp(mean + direction * cov, 0.2 * mean, 2.5 * mean);
}

// One cascade, trilinear over the 8 probes round the point (moved off the surface along its normal), each
// weighted by how much of its surroundings it has seen. The light, and the confidence (0 to 1).
void lc_cascade(uint c, float3 wp, float3 n, out float3 found, out float conf) {
    float s = lc_cell(c);
    float3 q = (wp + n * (LC_BIAS * s)) / s - 0.5;
    int3 i0 = int3(floor(q));
    float3 f = q - float3(i0);
    uint base = lc_cascade_base(c);
    float3 acc = 0;
    float wsum = 0;
    for (uint k = 0; k < 8; k++) {
        int3 bit = int3(k & 1, (k >> 1) & 1, k >> 2);
        float3 t3 = lerp(1.0 - f, f, float3(bit));
        float tw = t3.x * t3.y * t3.z;
        uint3 sl = uint3(lc_posmod(i0 + bit));
        uint at = base + (sl.x + LC_N * (sl.y + LC_N * sl.z)) * 4;
        float4 s0 = lc[at];
        float w = tw * saturate(s0.x / LC_W_FULL);
        if (w > 0.0) {
            acc += w * lc_eval(s0, lc[at + 1], lc[at + 2], lc[at + 3], n);
            wsum += w;
        }
    }
    found = wsum > 1e-6 ? acc / wsum : 0.0;
    conf = wsum;
}

// The finest cascade that holds the point (2 cells from its edge), handing over to the next coarser one at the edge.
void lc_sample(float3 wp, float3 n, out float3 found, out float conf, out uint served) {
    found = 0;
    conf = 0;
    served = LC_NC;
    for (uint c = 0; c < LC_NC; c++) {
        float s = lc_cell(c);
        int3 org = lc_origin(c).xyz;
        float3 pc = wp / s;
        float3 lo = pc - float3(org);
        float3 hi = float3(org + LC_N) - pc;
        float edge = min(min(lo.x, min(lo.y, lo.z)), min(hi.x, min(hi.y, hi.z)));
        if (edge >= LC_EDGE_FROM) {
            float own = (c + 1 < LC_NC) ? saturate((edge - LC_EDGE_FROM) / LC_EDGE_SPAN) : 1.0;
            float3 fa; float ca;
            lc_cascade(c, wp, n, fa, ca);
            served = c;
            if (own < 1.0) {
                float3 fb; float cb;
                lc_cascade(c + 1, wp, n, fb, cb);
                float wa = own * ca, wb = (1.0 - own) * cb;
                found = (fa * wa + fb * wb) / max(wa + wb, 1e-6);
                conf = wa + wb;
            } else {
                found = fa;
                conf = ca;
            }
            return;
        }
    }
}

#ifdef LC_SAMPLES
// The 64 x 36 cells of the light the visible surfaces send out, placed in the world with the title's depth and camera
// (two float4s each: the position and the patch's area in m^2; the radiance and 1 if it is a surface of the room).
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void lc_samples(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    int2 p = int2((float2(at.xy) + 0.5) * size / float2(CX, CY));
    float z;
    float3 w = lc_world(p, size, z);
    uint i = at.y * CX + at.x;
    float3 L = cells[i].rgb;
    float cell_sr = 4.0 * lc_tan_x() * lc_tan_y() / float(CELLS);
    bool ok = z < 300.0 && !lc_bad(L) && !lc_bad(w);
    lc[2 * i] = float4(ok ? w : 0.0, ok ? z * z * cell_sr : 0.0);
    lc[2 * i + 1] = float4(ok ? L : 0.0, ok ? 1.0 : 0.0);
}
#endif

#ifdef LC_PROBE
groupshared float4 lc_tile_a[64];
groupshared float4 lc_tile_b[64];
// One cascade a dispatch (lc_a.w): every probe gathers the placed samples (solid angle, softened, as the screen-space
// gather does), merges them into what it holds, and starts again where its slot holds another cell now.
[RootSignature(RS)]
[numthreads(4, 4, 4)]
void lc_probe(uint3 at : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint c = lc_a.w;
    int4 o4 = lc_origin(c);
    int3 org = o4.xyz;
    uint moved = uint(o4.w);
    int3 slot = int3(at);
    uint base = lc_cascade_base(c) + (at.x + LC_N * (at.y + LC_N * at.z)) * 4;
    float s = lc_cell(c);
    int3 cell = org + lc_posmod(slot - org);
    float3 P = (float3(cell) + 0.5) * s;
    int3 old = org - int3(lc_sext8(moved), lc_sext8(moved >> 8), lc_sext8(moved >> 16));
    int3 cell_old = old + lc_posmod(slot - old);
    bool fresh = ((lc_a.y >> (4 + c)) & 1u) != 0u || any(cell_old != cell);

    float W = 0;
    float3 Ls = 0, Ds = 0, Mr = 0, Mg = 0, Mb = 0;
    for (uint t = 0; t < CELLS; t += 64) {
        GroupMemoryBarrierWithGroupSync();
        lc_tile_a[gi] = lc[2 * (t + gi)];
        lc_tile_b[gi] = lc[2 * (t + gi) + 1];
        GroupMemoryBarrierWithGroupSync();
        for (uint k = 0; k < 64; k++) {
            float4 a = lc_tile_a[k];
            float4 b = lc_tile_b[k];
            float3 d = a.xyz - P;
            float dd = dot(d, d);
            float r2 = 0.36 * s * s + 4.0 * a.w;
            float w = a.w * b.w / (dd + r2);
            float3 dir = d * rsqrt(dd + 0.25 * r2);
            W += w;
            Ls += w * b.rgb;
            Ds += w * dir;
            Mr += w * b.r * dir;
            Mg += w * b.g * dir;
            Mb += w * b.b * dir;
        }
    }
    float4 s0 = lc[base], s1 = lc[base + 1], s2 = lc[base + 2], s3 = lc[base + 3];
    if (fresh) {
        s0 = 0; s1 = 0; s2 = 0; s3 = 0;
    }
    if (W > 1e-6) {
        float inv = 1.0 / W;
        float f[16] = { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w, s2.x, s2.y, s2.z, s2.w, s3.x, s3.y, s3.z, s3.w };
        float n[16] = { 0.0, Ls.x * inv, Ls.y * inv, Ls.z * inv, Ds.x * inv, Ds.y * inv, Ds.z * inv,
                        Mr.x * inv, Mr.y * inv, Mr.z * inv, Mg.x * inv, Mg.y * inv, Mg.z * inv, Mb.x * inv, Mb.y * inv, Mb.z * inv };
        float a = W / (f[0] + W);
        for (uint i = 1; i < 16; i++) f[i] = f[i] + a * (n[i] - f[i]);
        f[0] = min(f[0] + W, LC_W_MAX);
        s0 = float4(f[0], f[1], f[2], f[3]);
        s1 = float4(f[4], f[5], f[6], f[7]);
        s2 = float4(f[8], f[9], f[10], f[11]);
        s3 = float4(f[12], f[13], f[14], f[15]);
    } else if (!fresh) {
        return;
    }
    lc[base] = s0;
    lc[base + 1] = s1;
    lc[base + 2] = s2;
    lc[base + 3] = s3;
}
#endif
