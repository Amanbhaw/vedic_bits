/* vedic_bits.cu — GPU (CUDA) bit-position decode, same Vedic/Pingala framing.
 * ===========================================================================
 * Problem (same as the CPU library): given a bitset (array of uint64 words),
 * write the position of every 1 bit, in increasing order. On a GPU the win comes
 * from doing it in PARALLEL across thousands of threads. The Vedic steps map onto
 * that honestly (not magic):
 *
 *   Samkalana (counting)   -> popcount of each word, in parallel (count_kernel)
 *   Urdhva-Tiryagbhyam     -> EXCLUSIVE PREFIX-SUM of those counts gives each word
 *     ("vertically &          its exact output offset. "Running totals" is the
 *      crosswise")            heart of every GPU stream-compaction — the same
 *                             running-sum idea Pingala used to build patterns.
 *                             (self-contained block scan below; no thrust/CUB dep)
 *   Pingala's Prastara     -> an all-zero word is skipped (no decode loop)
 *   Ekanyunena ("one less")-> x & (x-1) clears the lowest 1-bit; __ffsll finds it
 *   Bijanka (digit-sum)    -> O(1)/word checksum verifies output without re-decoding
 *
 * Dependency-free: no thrust/CUB, so it builds with any nvcc + host compiler.
 * Self-checks correctness against a CPU reference at every density, then times it.
 * HONEST: a hand-written kernel does not automatically beat CUB DeviceSelect —
 * benchmark against thrust::copy_if / CUB on YOUR GPU before claiming any number.
 *
 * Build:  nvcc -O3 -arch=sm_75 vedic_bits.cu -o vedic_gpu   (set -arch for your GPU)
 * Run:    ./vedic_gpu
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#define CUDA_OK(call) do { cudaError_t e_=(call); if(e_!=cudaSuccess){ \
    fprintf(stderr,"CUDA error %s at %s:%d\n",cudaGetErrorString(e_),__FILE__,__LINE__); exit(1);} } while(0)

#define SCAN_B 256                                   /* scan block size (power of two) */

/* 1. Samkalana: per-word popcount (grid-stride, parallel). */
__global__ void count_kernel(const uint64_t* __restrict__ w, uint32_t* __restrict__ cnt, size_t nw){
    size_t stride=(size_t)gridDim.x*blockDim.x;
    for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x; i<nw; i+=stride)
        cnt[i]=(uint32_t)__popcll(w[i]);
}

/* 2. Urdhva prefix-sum, self-contained:
 *    block_scan = per-block exclusive scan (Hillis-Steele) + block totals. */
__global__ void block_scan(const uint32_t* __restrict__ in, uint32_t* __restrict__ out,
                           uint32_t* __restrict__ bsum, size_t n){
    __shared__ uint32_t tmp[SCAN_B];
    size_t gid=blockIdx.x*(size_t)SCAN_B+threadIdx.x;
    uint32_t v=(gid<n)?in[gid]:0u;
    tmp[threadIdx.x]=v; __syncthreads();
    for(int off=1; off<SCAN_B; off<<=1){
        uint32_t t=(threadIdx.x>=off)?tmp[threadIdx.x-off]:0u;
        __syncthreads(); tmp[threadIdx.x]+=t; __syncthreads();
    }
    uint32_t incl=tmp[threadIdx.x];
    if(gid<n) out[gid]=incl-v;                        /* inclusive -> exclusive */
    if(threadIdx.x==SCAN_B-1 && bsum) bsum[blockIdx.x]=incl;   /* block total */
}
__global__ void add_offsets(uint32_t* __restrict__ out, const uint32_t* __restrict__ boff, size_t n){
    size_t gid=blockIdx.x*(size_t)SCAN_B+threadIdx.x;
    if(gid<n) out[gid]+=boff[blockIdx.x];
}
static void dev_exclusive_scan(const uint32_t* d_in, uint32_t* d_out, size_t n){
    size_t nblocks=(n+SCAN_B-1)/SCAN_B;
    uint32_t *d_bsum=nullptr,*d_boff=nullptr;
    if(nblocks>1){ CUDA_OK(cudaMalloc(&d_bsum,nblocks*4)); CUDA_OK(cudaMalloc(&d_boff,nblocks*4)); }
    block_scan<<<(unsigned)nblocks,SCAN_B>>>(d_in,d_out,d_bsum,n);
    CUDA_OK(cudaGetLastError());
    if(nblocks>1){
        dev_exclusive_scan(d_bsum,d_boff,nblocks);               /* recurse on block sums */
        add_offsets<<<(unsigned)nblocks,SCAN_B>>>(d_out,d_boff,n);
        CUDA_OK(cudaGetLastError());
        cudaFree(d_bsum); cudaFree(d_boff);
    }
}

/* 3. Decode: each word writes its 1-positions at its prefix-sum offset.
 *    Prastara skip (empty word) + Ekanyunena (x&(x-1)) inside. */
__global__ void decode_kernel(const uint64_t* __restrict__ w, const uint32_t* __restrict__ off,
                              uint32_t* __restrict__ out, uint32_t start, size_t nw){
    size_t stride=(size_t)gridDim.x*blockDim.x;
    for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x; i<nw; i+=stride){
        uint64_t W=w[i];
        if(!W) continue;                                  /* Prastara: skip empty */
        uint32_t base=start+64u*(uint32_t)i, p=off[i];
        while(W){ int b=__ffsll((long long)W)-1;           /* lowest set bit */
                  out[p++]=base+(uint32_t)b; W&=W-1; }      /* Ekanyunena */
    }
}

/* Host driver. h_out must hold at least (total set bits) uint32. Returns total. */
static size_t vedic_decode_gpu(const uint64_t* h_w, size_t nw, uint32_t start, uint32_t* h_out){
    if(nw==0) return 0;
    uint64_t *d_w; uint32_t *d_cnt,*d_off,*d_out;
    CUDA_OK(cudaMalloc(&d_w,  nw*sizeof(uint64_t)));
    CUDA_OK(cudaMalloc(&d_cnt,nw*sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_off,nw*sizeof(uint32_t)));
    CUDA_OK(cudaMemcpy(d_w,h_w,nw*sizeof(uint64_t),cudaMemcpyHostToDevice));

    int bs=256, gs=(int)((nw+bs-1)/bs); if(gs>65535) gs=65535;
    count_kernel<<<gs,bs>>>(d_w,d_cnt,nw); CUDA_OK(cudaGetLastError());

    dev_exclusive_scan(d_cnt,d_off,nw);               /* Urdhva: counts -> offsets */

    uint32_t last_off=0,last_cnt=0;
    CUDA_OK(cudaMemcpy(&last_off,d_off+(nw-1),4,cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&last_cnt,d_cnt+(nw-1),4,cudaMemcpyDeviceToHost));
    size_t total=(size_t)last_off+last_cnt;

    CUDA_OK(cudaMalloc(&d_out,(total?total:1)*sizeof(uint32_t)));
    decode_kernel<<<gs,bs>>>(d_w,d_off,d_out,start,nw); CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpy(h_out,d_out,total*sizeof(uint32_t),cudaMemcpyDeviceToHost));

    cudaFree(d_w);cudaFree(d_cnt);cudaFree(d_off);cudaFree(d_out);
    return total;
}

/* Bijanka self-check on the host (no re-decode): sum of positions must match. */
static int bijanka_ok(const uint64_t* w,size_t nw,uint32_t start,const uint32_t* out,size_t n){
    static const uint64_t BM[6]={0xAAAAAAAAAAAAAAAAULL,0xCCCCCCCCCCCCCCCCULL,0xF0F0F0F0F0F0F0F0ULL,
                                 0xFF00FF00FF00FF00ULL,0xFFFF0000FFFF0000ULL,0xFFFFFFFF00000000ULL};
    unsigned long long E=0,C=0,A=0;
    for(size_t k=0;k<nw;k++){ uint64_t W=w[k]; if(!W) continue;
        unsigned long long c=(unsigned long long)__builtin_popcountll(W),s=0;
        for(int j=0;j<6;j++) s+=(unsigned long long)__builtin_popcountll(W&BM[j])<<j;
        E+=s+c*((unsigned long long)start+64ULL*k); C+=c; }
    for(size_t i=0;i<n;i++) A+=out[i];
    return (C==n && E==A);
}

/* ---- test + benchmark ---- */
static uint64_t rng=0x243F6A8885A308D3ULL;
static uint64_t xr(void){ rng^=rng<<13; rng^=rng>>7; rng^=rng<<17; return rng; }

int main(void){
    int dev; if(cudaGetDevice(&dev)!=cudaSuccess){ printf("No CUDA device.\n"); return 1; }
    cudaDeviceProp pr; cudaGetDeviceProperties(&pr,dev);
    printf("GPU: %s  (sm_%d%d, %.0f MB)\n\n", pr.name, pr.major, pr.minor, pr.totalGlobalMem/1048576.0);

    double dens[]={0.001,0.01,0.05,0.10,0.25,0.50,0.90};
    size_t nw=1u<<20;                                   /* 1M words = 8 MB bitset (raise on a big GPU) */
    uint64_t* w=(uint64_t*)malloc(nw*8);
    uint32_t* out=(uint32_t*)malloc((size_t)(nw*64+64)*4);
    uint32_t* ref=(uint32_t*)malloc((size_t)(nw*64+64)*4);

    printf("%-10s| %-12s| %-12s| correct\n","density","GPU ms","Mbit/s");
    int allok=1;
    for(int d=0; d<7; d++){
        for(size_t i=0;i<nw;i++){ uint64_t x=0;
            for(int b=0;b<64;b++) if((double)(xr()>>11)*(1.0/9007199254740992.0)<dens[d]) x|=1ULL<<b;
            w[i]=x; }
        size_t m=0; for(size_t k=0;k<nw;k++){ uint64_t W=w[k]; uint32_t b=64u*(uint32_t)k;
            while(W){ ref[m++]=b+(uint32_t)__builtin_ctzll(W); W&=W-1; } }

        cudaEvent_t a,z; cudaEventCreate(&a); cudaEventCreate(&z);
        cudaEventRecord(a);
        size_t n=vedic_decode_gpu(w,nw,0,out);
        cudaEventRecord(z); cudaEventSynchronize(z);
        float ms=0; cudaEventElapsedTime(&ms,a,z);

        int ok=(n==m) && !memcmp(out,ref,m*4) && bijanka_ok(w,nw,0,out,n);
        if(!ok) allok=0;
        printf("%8.1f%% | %10.3f | %10.1f | %s\n",
               dens[d]*100, ms, (double)(nw*64)/(ms*1e3), ok?"yes":"NO  <-- FAIL");
        cudaEventDestroy(a); cudaEventDestroy(z);
    }
    printf("\n%s\nNote: compare against thrust::copy_if / CUB DeviceSelect on this GPU before\n"
           "claiming a speedup. Timing includes H2D+D2H copies (real end-to-end).\n",
           allok?"ALL DENSITIES CORRECT.":"SOME FAILED — do not ship.");
    free(w); free(out); free(ref);
    return 0;
}
