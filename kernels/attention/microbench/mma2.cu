#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#define MMA(i) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
        :"+f"(c[i][0]),"+f"(c[i][1]),"+f"(c[i][2]),"+f"(c[i][3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
// mode 0: 32 mma; mode 1: 16 exp2 (scale, subtract max, exp2, sum); mode 2: both, back to back; mode 3: interleaved (1 exp2 after every 2 mma)
template<int MODE> __global__ void k(unsigned long long* out, int iters, const float* in){
  float c[32][4]; unsigned a[4]={threadIdx.x,3,5,7}, b[2]={11,13}; float s[16], sum=0, mx=in[threadIdx.x&7];
  for(int i=0;i<32;i++)for(int j=0;j<4;j++)c[i][j]=0;
  for(int i=0;i<16;i++)s[i]=in[(threadIdx.x+i)&63];
  long long t0=clock64();
  for(int it=0;it<iters;it++){
    if(MODE==1||MODE==2){
      #pragma unroll
      for(int i=0;i<16;i++){ s[i]=exp2f(s[i]*1.4427f-mx); sum+=s[i]; }
    }
    if(MODE==0||MODE==2){
      #pragma unroll
      for(int i=0;i<32;i++){ MMA(i) }
    }
    if(MODE==3){
      #pragma unroll
      for(int i=0;i<16;i++){ s[i]=exp2f(s[i]*1.4427f-mx); sum+=s[i]; MMA(2*i) MMA(2*i+1) }
    }
  }
  long long t1=clock64(); float r=sum; for(int i=0;i<32;i++)r+=c[i][0];
  if(threadIdx.x==0 && blockIdx.x==0) {out[0]=t1-t0;} if(r==12345.f) out[1]=1;
}
static int num_sms() { int dev = 0; cudaGetDevice(&dev); cudaDeviceProp p; cudaGetDeviceProperties(&p, dev); return p.multiProcessorCount; }   // SM count of the GPU in use (188 on RTX PRO 6000 Blackwell, 170 on RTX 5090)
int main(int argc,char**argv){int warps=atoi(argv[1]); int sms=num_sms(); unsigned long long*o; float* in; cudaMallocManaged(&o,16); cudaMallocManaged(&in,64*4);
  for(int i=0;i<64;i++)in[i]=0.001f*i; int iters=2000; double r[4];
  for(int m=0;m<4;m++){ for(int rep=0;rep<3;rep++){
      if(m==0)k<0><<<sms,warps*32>>>(o,iters,in); if(m==1)k<1><<<sms,warps*32>>>(o,iters,in);
      if(m==2)k<2><<<sms,warps*32>>>(o,iters,in); if(m==3)k<3><<<sms,warps*32>>>(o,iters,in); cudaDeviceSynchronize();}
    r[m]=(double)o[0]/iters; }
  printf("warps/SM=%d  cycles per k-step: 32 mma %.0f | 16 exp2 %.0f | back to back %.0f | interleaved %.0f\n",warps,r[0],r[1],r[2],r[3]);}
