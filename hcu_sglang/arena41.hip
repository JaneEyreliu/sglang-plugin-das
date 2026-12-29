// V4.1 experimental switches: 2 = small miss allocation, 4 = cache host row, 8 = one CTA fusion.
#ifndef MODE
#define MODE 0
#endif
// HY4 V4: loan every unpinned row in this request/layer to the current
// verification, then keep it resident. Extra page is never in the arena.
// All launches and the consuming FlashMLA must use one ordered stream.
#include <hip/hip_runtime.h>
#include <stdint.h>
using U=unsigned;
constexpr int H=8192,N=14336,S=278528,M=N/32;
struct Disk {int keys[N],cursor; unsigned short lookup[S];};
struct Temp { U pin[M],seen[S/32];int n,issued,src[N],dst[N];
#if (MODE & 4)
    int host_row[N];
#endif
};
struct Params {
    Disk *state;Temp *tmp;const int *x,*tokens,*loc,*scratch,*lens,*real;
    const int64_t *rid,*index;
    const uint4* host;uint4* kv;int *out,*stats;
    int rows,cap,len,xs,ys,hs,ds,nreq,nd,nh,li;
    __device__ int id(int b) const {
        if(b>=*real)return -1;
        long r=rid[b];return (r>=0 && r<nreq && stats[r*9+7]) ? int(r):-1;
    }
    __device__ int phys(int r,int a) const {
        return a<H?loc[r*ds+a]:scratch[r*(N-H)+a-H];
    }
};
__device__ __forceinline__ void pin_item(const Params& p,int b,int j,int r){
    int& z=p.out[b*p.ys+j];
    if(r<0){z=0;return;}
    auto &s=p.state[r];auto &t=p.tmp[b];
    int k=p.x[b*p.xs+j],l=p.lens[b*p.rows+j/2048];
    z=-1;
    if(k<0||k>=l)return;
    if(k>=l-64){
        for(int v=H;v<H+64;v++){
            int i=r*p.ds+v;
            if(p.tokens[i]==k && p.loc[i]>=0){z=p.loc[i];return;}
        }
    }
    if(k>=p.hs||k>=S){atomicAdd(p.stats+r*9+5,1);return;}
    int a=s.lookup[k];
    if(s.keys[a]==k){
        atomicOr(t.pin+a/32,1u<<(a&31));
        z=p.phys(r,a);
        return;
    }
    long h=p.index[(long)r*p.hs+k];
    if(h<0){atomicAdd(p.stats+r*9+8,1);return;}
    if(h>=p.nh){atomicAdd(p.stats+r*9+5,1);return;}
    z=-2;
    U bit=1u<<(k&31);
    if(!(atomicOr(t.seen+k/32,bit)&bit)){
        int m=atomicAdd(&t.n,1);
        t.src[m]=k;
#if (MODE & 4)
        t.host_row[m]=int(h);
#endif
    }
}
__global__ void arena_pin(Params p){
    int b=blockIdx.x;
    pin_item(p,b,blockIdx.y*256+threadIdx.x,p.id(b));
}
// 448 words = all 14336 hot+scratch rows. Each warp takes a contiguous
// slice. Excluding pins is sufficient because |hits| + |misses| <= rows*2048.
__device__ __forceinline__ void assign_rows(const Params& p){
    int b=blockIdx.x,r=p.id(b);
    if(r<0)return;
    auto& s=p.state[r];auto& t=p.tmp[b];
    int j=threadIdx.x,l=j&63,w=j/64;
    __shared__ int sums[7],cursor;
#if (MODE & 2)
    __shared__ int nmiss, short_path;
    if(!j){cursor=s.cursor;nmiss=t.n;}
    __syncthreads();
    int q=j+cursor;if(q>=M)q-=M;
    U mask=~t.pin[q];t.pin[q]=0;
    int m=nmiss;
    if(!m){
        if(!j){
            int* z=p.stats+r*9+(p.rows==7?2:0);
            z[0]++;t.issued=0;t.n=0;
        }
        return;
    }
    int n=__popc(mask),v=n;
    // Inspect the first 64 words before deciding whether other waves need ranks.
    if(!w){
        #pragma unroll
        for(int h=1;h<64;h*=2){
            int z=__shfl_up(v,h,64);
            if(l>=h)v+=z;
        }
        if(l==63){sums[0]=v;short_path=(v>=m);}
    }
    __syncthreads();
    if(!short_path){
        if(w){
            #pragma unroll
            for(int h=1;h<64;h*=2){
                int z=__shfl_up(v,h,64);
                if(l>=h)v+=z;
            }
            if(l==63)sums[w]=v;
        }
        __syncthreads();
    }else if(w)return;
    int offset=v-n;
    #pragma unroll
    for(int k=0;k<7;k++)if(w>k)offset+=sums[k];
#else
    if(!j)cursor=s.cursor;
    __syncthreads();
    int q=j+cursor;if(q>=M)q-=M;
    U mask=~t.pin[q];t.pin[q]=0;
    __shared__ int nmiss;
    if(!j)nmiss=t.n;
    __syncthreads();
    int n=__popc(mask),v=n,m=nmiss;
    #pragma unroll
    for(int h=1;h<64;h*=2){
        int z=__shfl_up(v,h,64);
        if(l>=h)v+=z;
    }
    if(l==63)sums[w]=v;
    __syncthreads();
    int offset=v-n;
    #pragma unroll
    for(int k=0;k<7;k++)if(w>k)offset+=sums[k];
#endif
    if(!j){
        int* z=p.stats+r*9+(p.rows==7?2:0);
        z[0]++;z[1]+=m;
        t.issued=m;t.n=0;
    }
    if(offset<m && offset+n>=m)s.cursor=(q+1==M?0:q+1);
    for(int i=offset;mask && i<m;i++,mask&=mask-1){
        int a=q*32+__ffs(mask)-1,k=t.src[i];
        // An obsolete reverse entry is harmless: keys[a] validates every lookup.
        s.lookup[k]=a;s.keys[a]=k;t.dst[i]=p.phys(r,a);
    }
}
__global__ __launch_bounds__(448) void arena_assign(Params p){
    assign_rows(p);
}
__global__ __launch_bounds__(448) void arena_prepare(Params p){
    int b=blockIdx.x,r=p.id(b);
    for(int j=threadIdx.x;j<p.len;j+=448)pin_item(p,b,j,r);
    // Exactly one block owns all top-k entries of this request, including padding.
    __syncthreads();
    assign_rows(p);
}
__global__ void arena_publish(Params p){
    int b=blockIdx.x,r=p.id(b),j=threadIdx.x,c=blockIdx.y;
    if(r<0)return;
    auto& s=p.state[r];auto& t=p.tmp[b];int m=t.issued;
    int v=c*256+j;
    if(v<p.len){
        int &o=p.out[b*p.ys+v];
        if(o==-2)o=p.phys(r,s.lookup[p.x[b*p.xs+v]]);
        if(o>=p.nd){o=-1;atomicAdd(p.stats+r*9+5,1);}
    }
    int lane=j&63;
    for(int i=c*4+j/64;i<m;i+=gridDim.y*4){
        int k=t.src[i],dst=t.dst[i];
        if(!lane)atomicAnd(t.seen+k/32,~(1u<<(k&31)));
#if (MODE & 4)
        long src=t.host_row[i];
#else
        long src=p.index[(long)r*p.hs+k];
#endif
        if(dst<0||dst>=p.nd||src<0||src>=p.nh){
            if(!lane)atomicAdd(p.stats+r*9+5,1);
        }else if(lane<41)p.kv[41LL*dst+lane]=p.host[41LL*src+lane];
    }
}
extern "C" int disk_size(){return sizeof(Disk);}
extern "C" int temp_size(){return sizeof(Temp);}
extern "C" int host_ptr(void* h,void** gpu){return int(hipHostGetDevicePointer(gpu,h,0));}
extern "C" int issue(Params *params,int bs,int mode,hipStream_t st){
    auto p=*params;
#if (MODE & 8)
    arena_prepare<<<bs,M,0,st>>>(p);
#else
    arena_pin<<<dim3(bs,p.len/256),256,0,st>>>(p);
    arena_assign<<<bs,M,0,st>>>(p);
#endif
    arena_publish<<<dim3(bs,p.len/256),256,0,st>>>(p);
    return int(hipGetLastError());
}
