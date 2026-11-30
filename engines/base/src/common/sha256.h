#ifndef VES_SHA256_INCLUDED
#define VES_SHA256_INCLUDED
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#if defined(_M_X64) || defined(__x86_64__)
#define VSHA_X86 1
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
#define VSHA_ARM 1
#include <arm_neon.h>
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1 << 6)
#endif
#endif
/* Streaming SHA-256 over the bytes actually consumed by a stage. Callers
 * identify their payload schema; this is not a later hash of a mutable path.
 * Whole blocks are hashed straight from the input, with the x86 SHA extensions
 * when the CPU has them (2026-10-12: the inventory store is written and read
 * through this hash, ~6.8 GB at a 10^3 box; the digests are the same). */
typedef struct VesSha256 { uint32_t h[8]; uint64_t bytes; size_t used; uint8_t block[64]; } VesSha256;
static int vsha_force_c = 0;   /* selftest: the portable path only */
static uint32_t vsha_rot(uint32_t x, unsigned n) { return (x>>n)|(x<<(32-n)); }
static void vsha_block_c(uint32_t hs[8], const uint8_t *p)
{
    static const uint32_t k[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = ((uint32_t)p[4*i]<<24)|((uint32_t)p[4*i+1]<<16)|((uint32_t)p[4*i+2]<<8)|p[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t a = w[i-15], b = w[i-2];
        w[i] = w[i-16]+(vsha_rot(a,7)^vsha_rot(a,18)^(a>>3))+w[i-7]+(vsha_rot(b,17)^vsha_rot(b,19)^(b>>10));
    }
    uint32_t a=hs[0],b=hs[1],c=hs[2],d=hs[3],e=hs[4],f=hs[5],g=hs[6],h=hs[7];
    for (int i = 0; i < 64; i++) {
        uint32_t t1=h+(vsha_rot(e,6)^vsha_rot(e,11)^vsha_rot(e,25))+((e&f)^(~e&g))+k[i]+w[i];
        uint32_t t2=(vsha_rot(a,2)^vsha_rot(a,13)^vsha_rot(a,22))+((a&b)^(a&c)^(b&c));
        h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
    }
    hs[0]+=a;hs[1]+=b;hs[2]+=c;hs[3]+=d;hs[4]+=e;hs[5]+=f;hs[6]+=g;hs[7]+=h;
}
#ifdef VSHA_X86
static int vsha_have_ni(void)
{
    static int cached = -1;
    if (cached < 0) {
        int ebx7 = 0, ecx1 = 0;
#ifdef _MSC_VER
        int r[4]; __cpuidex(r, 7, 0); ebx7 = r[1]; __cpuid(r, 1); ecx1 = r[2];
#else
        unsigned a, b, c, d;
        if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) ebx7 = (int)b;
        if (__get_cpuid(1, &a, &b, &c, &d)) ecx1 = (int)c;
#endif
        cached = ((ebx7 >> 29) & 1) && ((ecx1 >> 19) & 1) && ((ecx1 >> 9) & 1);   /* SHA, SSE4.1, SSSE3 */
    }
    return cached;
}
#define VSHA_K(hi, lo) _mm_set_epi64x((long long)(hi), (long long)(lo))
#define VSHA_ROUNDS(msg_k) do { MSG = (msg_k); STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG); \
    MSG = _mm_shuffle_epi32(MSG, 0x0E); STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG); } while (0)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("sha,sse4.1,ssse3")))
#endif
static void vsha_blocks_ni(uint32_t state[8], const uint8_t *data, size_t nblocks)
{
    __m128i STATE0, STATE1, MSG, TMP, MSG0, MSG1, MSG2, MSG3, ABEF_SAVE, CDGH_SAVE;
    const __m128i MASK = VSHA_K(0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL);
    TMP = _mm_loadu_si128((const __m128i *)&state[0]);
    STATE1 = _mm_loadu_si128((const __m128i *)&state[4]);
    TMP = _mm_shuffle_epi32(TMP, 0xB1);            /* CDAB */
    STATE1 = _mm_shuffle_epi32(STATE1, 0x1B);      /* EFGH */
    STATE0 = _mm_alignr_epi8(TMP, STATE1, 8);      /* ABEF */
    STATE1 = _mm_blend_epi16(STATE1, TMP, 0xF0);   /* CDGH */
    while (nblocks--) {
        ABEF_SAVE = STATE0; CDGH_SAVE = STATE1;
        MSG0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(data + 0)), MASK);
        VSHA_ROUNDS(_mm_add_epi32(MSG0, VSHA_K(0xE9B5DBA5B5C0FBCFULL, 0x71374491428A2F98ULL)));
        MSG1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(data + 16)), MASK);
        VSHA_ROUNDS(_mm_add_epi32(MSG1, VSHA_K(0xAB1C5ED5923F82A4ULL, 0x59F111F13956C25BULL)));
        MSG0 = _mm_sha256msg1_epu32(MSG0, MSG1);
        MSG2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(data + 32)), MASK);
        VSHA_ROUNDS(_mm_add_epi32(MSG2, VSHA_K(0x550C7DC3243185BEULL, 0x12835B01D807AA98ULL)));
        MSG1 = _mm_sha256msg1_epu32(MSG1, MSG2);
        MSG3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(data + 48)), MASK);
        MSG = _mm_add_epi32(MSG3, VSHA_K(0xC19BF1749BDC06A7ULL, 0x80DEB1FE72BE5D74ULL));
        STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
        TMP = _mm_alignr_epi8(MSG3, MSG2, 4); MSG0 = _mm_add_epi32(MSG0, TMP); MSG0 = _mm_sha256msg2_epu32(MSG0, MSG3);
        MSG = _mm_shuffle_epi32(MSG, 0x0E); STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
        MSG2 = _mm_sha256msg1_epu32(MSG2, MSG3);
        /* rounds 16-51: the four message registers rotate; each group adds the next schedule words */
#define VSHA_GROUP(cur, prev, next, nnext, hi, lo) do { \
        MSG = _mm_add_epi32(cur, VSHA_K(hi, lo)); STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG); \
        TMP = _mm_alignr_epi8(cur, prev, 4); next = _mm_add_epi32(next, TMP); next = _mm_sha256msg2_epu32(next, cur); \
        MSG = _mm_shuffle_epi32(MSG, 0x0E); STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG); \
        nnext = _mm_sha256msg1_epu32(nnext, cur); } while (0)
        VSHA_GROUP(MSG0, MSG3, MSG1, MSG3, 0x240CA1CC0FC19DC6ULL, 0xEFBE4786E49B69C1ULL);   /* 16-19 */
        VSHA_GROUP(MSG1, MSG0, MSG2, MSG0, 0x76F988DA5CB0A9DCULL, 0x4A7484AA2DE92C6FULL);   /* 20-23 */
        VSHA_GROUP(MSG2, MSG1, MSG3, MSG1, 0xBF597FC7B00327C8ULL, 0xA831C66D983E5152ULL);   /* 24-27 */
        VSHA_GROUP(MSG3, MSG2, MSG0, MSG2, 0x1429296706CA6351ULL, 0xD5A79147C6E00BF3ULL);   /* 28-31 */
        VSHA_GROUP(MSG0, MSG3, MSG1, MSG3, 0x53380D134D2C6DFCULL, 0x2E1B213827B70A85ULL);   /* 32-35 */
        VSHA_GROUP(MSG1, MSG0, MSG2, MSG0, 0x92722C8581C2C92EULL, 0x766A0ABB650A7354ULL);   /* 36-39 */
        VSHA_GROUP(MSG2, MSG1, MSG3, MSG1, 0xC76C51A3C24B8B70ULL, 0xA81A664BA2BFE8A1ULL);   /* 40-43 */
        VSHA_GROUP(MSG3, MSG2, MSG0, MSG2, 0x106AA070F40E3585ULL, 0xD6990624D192E819ULL);   /* 44-47 */
        VSHA_GROUP(MSG0, MSG3, MSG1, MSG3, 0x34B0BCB52748774CULL, 0x1E376C0819A4C116ULL);   /* 48-51 */
#undef VSHA_GROUP
        /* rounds 52-63: the schedule's last words, no further msg1 */
        MSG = _mm_add_epi32(MSG1, VSHA_K(0x682E6FF35B9CCA4FULL, 0x4ED8AA4A391C0CB3ULL));
        STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
        TMP = _mm_alignr_epi8(MSG1, MSG0, 4); MSG2 = _mm_add_epi32(MSG2, TMP); MSG2 = _mm_sha256msg2_epu32(MSG2, MSG1);
        MSG = _mm_shuffle_epi32(MSG, 0x0E); STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
        MSG = _mm_add_epi32(MSG2, VSHA_K(0x8CC7020884C87814ULL, 0x78A5636F748F82EEULL));
        STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
        TMP = _mm_alignr_epi8(MSG2, MSG1, 4); MSG3 = _mm_add_epi32(MSG3, TMP); MSG3 = _mm_sha256msg2_epu32(MSG3, MSG2);
        MSG = _mm_shuffle_epi32(MSG, 0x0E); STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
        VSHA_ROUNDS(_mm_add_epi32(MSG3, VSHA_K(0xC67178F2BEF9A3F7ULL, 0xA4506CEB90BEFFFAULL)));
        STATE0 = _mm_add_epi32(STATE0, ABEF_SAVE);
        STATE1 = _mm_add_epi32(STATE1, CDGH_SAVE);
        data += 64;
    }
    TMP = _mm_shuffle_epi32(STATE0, 0x1B);         /* FEBA */
    STATE1 = _mm_shuffle_epi32(STATE1, 0xB1);      /* DCHG */
    STATE0 = _mm_blend_epi16(TMP, STATE1, 0xF0);   /* DCBA */
    STATE1 = _mm_alignr_epi8(STATE1, TMP, 8);      /* ABEF */
    _mm_storeu_si128((__m128i *)&state[0], STATE0);
    _mm_storeu_si128((__m128i *)&state[4], STATE1);
}
#undef VSHA_ROUNDS
#undef VSHA_K
#endif
#ifdef VSHA_ARM
/* (2026-10-27, vesuvius-c-22) The ARMv8 SHA-2 instructions where the CPU has them (the tested AArch64 CPU: the grow-join's
 * checkpoints of 22-65 GB were written and read at ~150 MB/s through the portable path, 147-420 s a save, 4 saves a
 * round).  The same digests (VesSha256_selftest, against the portable path). */
static int vsha_have_arm(void)
{
    static int cached = -1;
    if (cached < 0) cached = (getauxval(AT_HWCAP) & HWCAP_SHA2) != 0;
    return cached;
}
/* four rounds: hash with wk, and (when su) extend the schedule word block m0 from m1, m2, m3 */
#define VSHA_ARM4(wk, m0, m1, m2, m3, kn, next) do { \
    m0 = vsha256su0q_u32(m0, m1); T2 = S0; next = vaddq_u32(m1, vld1q_u32(K + (kn))); \
    S0 = vsha256hq_u32(S0, S1, wk); S1 = vsha256h2q_u32(S1, T2, wk); m0 = vsha256su1q_u32(m0, m2, m3); } while (0)
#define VSHA_ARM4_LAST(wk) do { T2 = S0; S0 = vsha256hq_u32(S0, S1, wk); S1 = vsha256h2q_u32(S1, T2, wk); } while (0)
__attribute__((target("+sha2")))
static void vsha_blocks_arm(uint32_t state[8], const uint8_t *data, size_t nblocks)
{
    static const uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32x4_t S0 = vld1q_u32(state), S1 = vld1q_u32(state + 4);
    while (nblocks--) {
        uint32x4_t A0 = S0, A1 = S1, T0, T1, T2;
        uint32x4_t M0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data)));
        uint32x4_t M1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 16)));
        uint32x4_t M2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 32)));
        uint32x4_t M3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 48)));
        T0 = vaddq_u32(M0, vld1q_u32(K));
        VSHA_ARM4(T0, M0, M1, M2, M3, 4, T1);     /* rounds 0-3 */
        VSHA_ARM4(T1, M1, M2, M3, M0, 8, T0);     /* 4-7 */
        VSHA_ARM4(T0, M2, M3, M0, M1, 12, T1);    /* 8-11 */
        VSHA_ARM4(T1, M3, M0, M1, M2, 16, T0);    /* 12-15 */
        VSHA_ARM4(T0, M0, M1, M2, M3, 20, T1);    /* 16-19 */
        VSHA_ARM4(T1, M1, M2, M3, M0, 24, T0);    /* 20-23 */
        VSHA_ARM4(T0, M2, M3, M0, M1, 28, T1);    /* 24-27 */
        VSHA_ARM4(T1, M3, M0, M1, M2, 32, T0);    /* 28-31 */
        VSHA_ARM4(T0, M0, M1, M2, M3, 36, T1);    /* 32-35 */
        VSHA_ARM4(T1, M1, M2, M3, M0, 40, T0);    /* 36-39 */
        VSHA_ARM4(T0, M2, M3, M0, M1, 44, T1);    /* 40-43 */
        VSHA_ARM4(T1, M3, M0, M1, M2, 48, T0);    /* 44-47 */
        T1 = vaddq_u32(M1, vld1q_u32(K + 52)); VSHA_ARM4_LAST(T0);   /* 48-51 */
        T0 = vaddq_u32(M2, vld1q_u32(K + 56)); VSHA_ARM4_LAST(T1);   /* 52-55 */
        T1 = vaddq_u32(M3, vld1q_u32(K + 60)); VSHA_ARM4_LAST(T0);   /* 56-59 */
        VSHA_ARM4_LAST(T1);                                          /* 60-63 */
        S0 = vaddq_u32(S0, A0); S1 = vaddq_u32(S1, A1);
        data += 64;
    }
    vst1q_u32(state, S0); vst1q_u32(state + 4, S1);
}
#undef VSHA_ARM4
#undef VSHA_ARM4_LAST
#endif
static void vsha_blocks(uint32_t h[8], const uint8_t *p, size_t nblocks)
{
#ifdef VSHA_X86
    if (!vsha_force_c && vsha_have_ni()) { vsha_blocks_ni(h, p, nblocks); return; }
#endif
#ifdef VSHA_ARM
    if (!vsha_force_c && vsha_have_arm()) { vsha_blocks_arm(h, p, nblocks); return; }
#endif
    for (size_t i = 0; i < nblocks; i++) vsha_block_c(h, p + 64*i);
}
static void VesSha256_init(VesSha256 *s)
{
    static const uint32_t initial[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    memcpy(s->h,initial,sizeof initial);s->bytes=0;s->used=0;
}
static void VesSha256_update(VesSha256 *s, const void *data, size_t n)
{
    const uint8_t *p=data;s->bytes+=(uint64_t)n;
    if(s->used){size_t take=64-s->used;if(take>n)take=n;memcpy(s->block+s->used,p,take);s->used+=take;p+=take;n-=take;
        if(s->used==64){vsha_blocks(s->h,s->block,1);s->used=0;}}
    if(n>=64){size_t nb=n/64;vsha_blocks(s->h,p,nb);p+=64*nb;n-=64*nb;}
    if(n){memcpy(s->block,p,n);s->used=n;}
}
static void VesSha256_hex(VesSha256 *s, char out[65])
{
    uint64_t bits=s->bytes*8;uint8_t pad[128]={0x80};size_t n=s->used<56?56-s->used:120-s->used;
    for(int i=0;i<8;i++)pad[n+i]=(uint8_t)(bits>>(56-8*i));VesSha256_update(s,pad,n+8);
    static const char hex[]="0123456789abcdef";
    for(int i=0;i<32;i++){uint8_t v=(uint8_t)(s->h[i/4]>>(24-8*(i%4)));out[2*i]=hex[v>>4];out[2*i+1]=hex[v&15];}out[64]=0;
}
/* The known vectors, and the accelerated path against the portable one on pseudo-random buffers of every length up to
 * 1,100 bytes fed in pseudo-random pieces. Returns the failures. */
static inline int VesSha256_selftest(void)
{
    int fails = 0; char hx[65]; VesSha256 s;
    VesSha256_init(&s); VesSha256_update(&s, "abc", 3); VesSha256_hex(&s, hx);
    fails += strcmp(hx, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") != 0;
    VesSha256_init(&s); VesSha256_hex(&s, hx);
    fails += strcmp(hx, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") != 0;
    VesSha256_init(&s);
    VesSha256_update(&s, "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", 56); VesSha256_hex(&s, hx);
    fails += strcmp(hx, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") != 0;
    static uint8_t buf[1100]; uint32_t x = 2463534242u;
    for (size_t i = 0; i < sizeof buf; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; buf[i] = (uint8_t)x; }
    for (size_t len = 0; len <= sizeof buf; len += 1 + len / 64) {
        char a[65], c[65];
        for (int path = 0; path < 2; path++) {
            vsha_force_c = path; VesSha256_init(&s);
            size_t at = 0; uint32_t y = (uint32_t)len * 2654435761u + 1u;
            while (at < len) { y ^= y << 13; y ^= y >> 17; y ^= y << 5; size_t take = 1 + y % 200; if (take > len - at) take = len - at;
                VesSha256_update(&s, buf + at, take); at += take; }
            VesSha256_hex(&s, path ? c : a);
        }
        vsha_force_c = 0;
        fails += strcmp(a, c) != 0;
    }
    return fails;
}
#endif
