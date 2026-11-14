/* bench_vedic.c — module speed: auto backend vs scalar (ns per set bit, median of 21) */
#include "vedic_bits.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static uint64_t rng = 88172645463325252ULL;
static uint64_t xr(void){ rng^=rng<<13; rng^=rng>>7; rng^=rng<<17; return rng; }
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static int cmp(const void*a,const void*b){ double x=*(const double*)a,y=*(const double*)b; return (x>y)-(x<y); }
static double med(const uint64_t*w,size_t nw,uint32_t*out,size_t*n){ double t[21];
  for(int r=0;r<21;r++){ double a=now(); *n=vedic_decode(w,nw,0,out); t[r]=now()-a; } qsort(t,21,8,cmp); return t[10]; }
int main(void){
  size_t nw = 1u<<16; uint64_t *w = malloc(nw*8); uint32_t *out = malloc((nw*64+64)*4);
  double dens[] = {0.001,0.01,0.05,0.10,0.25,0.50,0.90};
  printf("backend: %s\n%-8s| %-12s| %-12s| speedup\n", vedic_backend(), "density", "module", "scalar");
  for (int d = 0; d < 7; d++) {
    for (size_t i=0;i<nw;i++){ uint64_t x=0; for(int b=0;b<64;b++) if((xr()%100000)<dens[d]*100000) x|=1ULL<<b; w[i]=x; }
    size_t n; vedic_force_scalar(0); double a = med(w,nw,out,&n);
    vedic_force_scalar(1); double s = med(w,nw,out,&n); vedic_force_scalar(0);
    printf("%6.1f%% | %8.3f ns | %8.3f ns | %.1fx\n", dens[d]*100, a*1e9/n, s*1e9/n, s/a);
  }
}
