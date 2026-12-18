#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
__global__ void k(unsigned long long* out, int iters, unsigned seed){
  float c[16][4]; unsigned a[4]={seed+threadIdx.x,seed*3,seed*5,seed*7}, b[2]={seed*11,seed*13};
  for(int i=0;i<16;i++)for(int j=0;j<4;j++)c[i][j]=0;
  long long t0=clock64();
  for(int it=0;it<iters;it++){
    #pragma unroll
    for(int i=0;i<16;i++){
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        :"+f"(c[i][0]),"+f"(c[i][1]),"+f"(c[i][2]),"+f"(c[i][3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
    }
  }
  long long t1=clock64(); float s=0; for(int i=0;i<16;i++)s+=c[i][0];
  if(threadIdx.x==0 && blockIdx.x==0) {out[0]=t1-t0; out[1]=(unsigned long long)s;}
}
static int num_sms() { int dev = 0; cudaGetDevice(&dev); cudaDeviceProp p; cudaGetDeviceProperties(&p, dev); return p.multiProcessorCount; }   // SM count of the GPU in use (188 on RTX PRO 6000 Blackwell, 170 on RTX 5090)
int main(int argc,char**argv){int warps=atoi(argv[1]); int sms=num_sms(); unsigned long long*o; cudaMallocManaged(&o,16); int iters=2000;
  for(int r=0;r<3;r++){k<<<sms,warps*32>>>(o,iters,0); cudaDeviceSynchronize();}
  printf("warps/SM=%d  %.2f cyc per mma per warp\n",warps,(double)o[0]/(iters*16.0));}
