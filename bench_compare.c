/* bench_compare.c — vedic_bits vs the STANDARD bit-decoding techniques.
 *
 * Decodes the SAME random bitsets with four methods and times each:
 *   1. scalar-ctz   while(W){ out=base+ctz(W); W&=W-1; }   (classic; the baseline
 *                   simdjson, Roaring and almost every library fall back to)
 *   2. byte-LUT     256-entry table, 8 bytes per word       (classic table method)
 *   3. vpcompressb  AVX-512 _mm512_maskz_compress_epi8       (the method Daniel
 *                   Lemire popularised; simdjson/Roaring's AVX-512 fast path)
 *   4. vedic_bits   the library's density-adaptive kernel
 *
 * This is an HONEST, reproducible comparison: methods 1-3 are faithful reference
 * implementations of the well-known techniques, clearly labelled as such. It does
 * NOT link the simdjson/Roaring binaries — if you want those exact names in your
 * numbers, build them in; the algorithms here are the same ones they use.
 *
 * Every method must produce BYTE-IDENTICAL output (checked, else it aborts) — a
 * speed number is meaningless if the answer is wrong.
 *
 * Build:  make compare        Run:  ./bench_compare
 * The AVX-512 rows only run on an Ice Lake+/Zen 4+ CPU; on an older CPU they print
 * "N/A" and only the scalar methods are compared. Run it on your Xeon for the
 * real AVX-512 numbers — those are the ones to put in a post.
 */
#include "vedic_bits.h"
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rng = 0x243F6A8885A308D3ULL;
static uint64_t xr(void){ rng^=rng<<13; rng^=rng>>7; rng^=rng<<17; return rng; }
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static int dcmp(const void*a,const void*b){ double x=*(const double*)a,y=*(const double*)b; return (x>y)-(x<y); }

static const uint8_t IOTA8[64] = {
     0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,
    32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63};

/* ---- 1. scalar CTZ/BLSR ---- */
static size_t dec_ctz(const uint64_t*w,size_t nw,uint32_t base,uint32_t*out){
    size_t n=0;
    for(size_t k=0;k<nw;k++){ uint64_t W=w[k]; uint32_t b=base+64u*(uint32_t)k;
        while(W){ out[n++]=b+(uint32_t)__builtin_ctzll(W); W&=W-1; } }
    return n;
}

/* ---- 2. byte LUT ---- */
static uint8_t LUTpos[256][8]; static uint8_t LUTcnt[256];
static void lut_init(void){ for(int b=0;b<256;b++){ int j=0; for(int i=0;i<8;i++) if((b>>i)&1) LUTpos[b][j++]=(uint8_t)i; LUTcnt[b]=(uint8_t)j; } }
static size_t dec_lut(const uint64_t*w,size_t nw,uint32_t base,uint32_t*out){
    size_t n=0;
    for(size_t k=0;k<nw;k++){ uint64_t W=w[k]; uint32_t b=base+64u*(uint32_t)k;
        for(int by=0;by<8;by++){ unsigned x=(unsigned)((W>>(8*by))&255); uint32_t bb=b+8u*(unsigned)by; int c=LUTcnt[x];
            for(int t=0;t<c;t++) out[n++]=bb+LUTpos[x][t]; } }
    return n;
}

/* ---- 3. AVX-512 VPCOMPRESSB (Lemire-style reference) ---- */
#define AT __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt")))
AT static size_t dec_vpcompress(const uint64_t*w,size_t nw,uint32_t base,uint32_t*out){
    const __m512i iota=_mm512_loadu_si512((const void*)IOTA8);
    size_t n=0;
    for(size_t k=0;k<nw;k++){ uint64_t W=w[k]; int c=(int)_mm_popcnt_u64(W);
        __m512i ix=_mm512_maskz_compress_epi8(W,iota);
        __m512i st=_mm512_set1_epi32((int)(base+64u*(uint32_t)k));
        _mm512_storeu_si512(out+n,    _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(ix)),st));
        _mm512_storeu_si512(out+n+16, _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(ix,1)),st));
        _mm512_storeu_si512(out+n+32, _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(ix,2)),st));
        _mm512_storeu_si512(out+n+48, _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(ix,3)),st));
        n+=(size_t)c; }
    return n;
}

static int has_avx512(void){
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")
        && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vbmi2");
}

/* fill one bitset: mode 0 = uniform density d, mode 1 = clustered (5% hot words) */
static void fill(uint64_t*w,size_t nw,int mode,double d){
    for(size_t i=0;i<nw;i++){ uint64_t x=0;
        if(mode==0){ for(int b=0;b<64;b++) if((double)(xr()>>11)*(1.0/9007199254740992.0)<d) x|=1ULL<<b; }
        else        x=((double)(xr()>>11)*(1.0/9007199254740992.0)<0.05)?xr():0;
        w[i]=x; }
}

typedef size_t (*decfn)(const uint64_t*,size_t,uint32_t,uint32_t*);
static double med31(decfn f,const uint64_t*w,size_t nw,uint32_t*out,size_t*n){
    double t[31];
    for(int r=0;r<31;r++){ double a=now(); *n=f(w,nw,0,out); t[r]=now()-a; }
    qsort(t,31,sizeof(double),dcmp); return t[15];
}

int main(void){
    lut_init();
    int avx=has_avx512();
    size_t nw=1u<<16;
    uint64_t *w=malloc(nw*8);
    size_t cap=nw*64+128;                           /* slack for vpcompress over-store */
    uint32_t *out=malloc(cap*4), *ref=malloc(cap*4);

    struct { int mode; double d; const char*name; } cases[] = {
        {0,0.001,"uniform 0.1%"}, {0,0.01,"uniform 1%"}, {0,0.05,"uniform 5%"},
        {0,0.10,"uniform 10%"},   {0,0.25,"uniform 25%"},{0,0.50,"uniform 50%"},
        {0,0.90,"uniform 90%"},   {1,0.0, "clustered"},
    };
    int NC=(int)(sizeof cases/sizeof *cases);

    printf("vedic_bits backend: %s   | AVX-512 on this CPU: %s\n",
           vedic_backend(), avx?"yes":"NO (scalar only — run on Ice Lake+/Zen4+ for AVX-512 rows)");
    printf("timing: ns per set bit, median of 31, %zu words/run\n\n", nw);
    printf("%-14s| %-10s| %-10s| %-12s| %-12s| vedic vs best-other\n",
           "case","scalar-ctz","byte-LUT","vpcompressb","vedic_bits");

    int vedic_wins=0, vedic_ties=0, total=0;
    for(int ci=0; ci<NC; ci++){
        fill(w,nw,cases[ci].mode,cases[ci].d);
        size_t n_ctz,n_lut,n_vp=0,n_ved;

        double t_ctz=med31(dec_ctz,w,nw,out,&n_ctz);
        memcpy(ref,out,n_ctz*4);                    /* reference answer */
        double t_lut=med31(dec_lut,w,nw,out,&n_lut);
        if(n_lut!=n_ctz||memcmp(out,ref,n_ctz*4)){ printf("MISMATCH byte-LUT case '%s'\n",cases[ci].name); return 2; }

        double t_vp=0;
        if(avx){ t_vp=med31(dec_vpcompress,w,nw,out,&n_vp);
            if(n_vp!=n_ctz||memcmp(out,ref,n_ctz*4)){ printf("MISMATCH vpcompressb case '%s'\n",cases[ci].name); return 2; } }

        double t_ved=med31(vedic_decode,w,nw,out,&n_ved);
        if(n_ved!=n_ctz||memcmp(out,ref,n_ctz*4)){ printf("MISMATCH vedic case '%s'\n",cases[ci].name); return 2; }

        double bits=(double)n_ctz;
        double v=t_ved*1e9/bits;
        /* best of the OTHER methods available */
        double best=t_ctz; if(t_lut<best)best=t_lut; if(avx&&t_vp<best)best=t_vp;
        double bestns=best*1e9/bits;
        double ratio=bestns/v;
        total++;
        if(ratio>1.02) vedic_wins++; else if(ratio>=0.98) vedic_ties++;

        printf("%-14s| %8.3f | %8.3f | ", cases[ci].name, t_ctz*1e9/bits, t_lut*1e9/bits);
        if(avx) printf("%8.3f | ", t_vp*1e9/bits); else printf("%8s | ","N/A");
        printf("%8.3f | %.2fx  %s\n", v, ratio,
               ratio>1.02?"FASTER":(ratio>=0.98?"equal":"slower"));
    }
    printf("\nvedic_bits vs the best standard method per case: "
           "FASTER in %d, equal in %d, slower in %d  (of %d)\n",
           vedic_wins, vedic_ties, total-vedic_wins-vedic_ties, total);
    if(!avx) printf("^ scalar-only run. The headline numbers come from an AVX-512 CPU.\n");
    free(w); free(out); free(ref);
    return 0;
}
