#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <vector>

namespace ext = hipblaslt_ext;
struct Matmul {
    hipblasLtHandle_t lt{};
    hipblasLtMatmulDesc_t op{};
    hipblasLtMatrixLayout_t a{}, b{}, d{};
    hipblasLtMatmulPreference_t pref{};
    ~Matmul() {
        if (pref) hipblasLtMatmulPreferenceDestroy(pref);
        if (d) hipblasLtMatrixLayoutDestroy(d);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (op) hipblasLtMatmulDescDestroy(op);
        if (lt) hipblasLtDestroy(lt);
    }
};
#define CHECK(expr) do { if ((expr) != HIPBLAS_STATUS_SUCCESS) return -__LINE__; } while (0)

extern "C" int run_lm(const void *x,const void *w,void *y,int m,int n,int k,int index,
                       int *selected,hipStream_t stream) {
    Matmul g;
    float alpha=1.f, beta=0.f;
    auto trans=HIPBLAS_OP_T;
    CHECK(hipblasLtCreate(&g.lt));
    CHECK(hipblasLtMatmulDescCreate(&g.op,HIPBLAS_COMPUTE_32F,HIP_R_32F));
    CHECK(hipblasLtMatmulDescSetAttribute(g.op,HIPBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    CHECK(hipblasLtMatrixLayoutCreate(&g.a,HIP_R_16BF,k,n,k));
    CHECK(hipblasLtMatrixLayoutCreate(&g.b,HIP_R_16BF,k,m,k));
    CHECK(hipblasLtMatrixLayoutCreate(&g.d,HIP_R_32F,n,m,n));
    std::vector<hipblasLtMatmulHeuristicResult_t> list;
    if (index<0) {
        CHECK(hipblasLtMatmulPreferenceCreate(&g.pref));
        uint64_t bytes=0;
        CHECK(hipblasLtMatmulPreferenceSetAttribute(g.pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
        list.resize(8);
        int count=0;
        CHECK(hipblasLtMatmulAlgoGetHeuristic(g.lt,g.op,g.a,g.b,g.d,g.d,g.pref,8,list.data(),&count));
        list.resize(count);
    } else {
        CHECK(ext::getAllAlgos(g.lt,ext::GemmType::HIPBLASLT_GEMM,HIPBLAS_OP_T,HIPBLAS_OP_N,
                                HIP_R_16BF,HIP_R_16BF,HIP_R_32F,HIP_R_32F,HIPBLAS_COMPUTE_32F,list));
    }
    for(auto &h : list) {
        int id=ext::getIndexFromAlgo(h.algo);
        if(index>=0 && id!=index) continue;
        size_t bytes=0;
        if(ext::matmulIsAlgoSupported(g.lt,g.op,&alpha,g.a,g.b,&beta,g.d,g.d,h.algo,bytes)
           != HIPBLAS_STATUS_SUCCESS || bytes) continue;
        *selected=id;
        CHECK(hipblasLtMatmul(g.lt,g.op,&alpha,w,g.a,x,g.b,&beta,y,g.d,y,g.d,&h.algo,nullptr,0,stream));
        return 0;
    }
    return 1;
}
