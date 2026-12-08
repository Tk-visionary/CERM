// Weighted moments without a scaled design; vectorize the contiguous
// row-wise rank-one update. Compiled for the local CPU only.
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <vector>

extern "C" void weighted_gram(const double* A,const double* w,int n,int p,double* H) {
    // Accumulate a rectangular cache tile of the lower triangle.
    constexpr int tile=48;
    for(int j=0;j<p;j+=tile) {
        const int jend=std::min(p,j+tile);
        for(int k=0;k<=j;k+=tile) {
            const int kend=std::min(p,k+tile);
            for(int i=0;i<n;++i) {
                const double* a=A+static_cast<std::size_t>(i)*p;
                const double t=w[i];
                for(int u=j;u<jend;++u) {
                    const double v=t*a[u];
                    double* h=H+static_cast<std::size_t>(u)*p;
                    const int end=std::min(kend,u+1);
                    for(int z=k;z<end;++z)h[z]+=v*a[z];
                }
            }
        }
    }
    for(int j=0;j<p;++j)
        for(int k=0;k<j;++k)
            H[static_cast<std::size_t>(k)*p+j]=H[static_cast<std::size_t>(j)*p+k];
}

extern "C" void hessian_action(const double* A,const double* w,const double* d,
 const double* pen,int n,int p,double* out) {
    for(int j=0;j<p;++j)out[j]=pen[j]*d[j];
    for(int i=0;i<n;++i) {
        const double* a=A+static_cast<std::size_t>(i)*p;
        double v=0.;
        // Four independent accumulators allow SIMD reductions without
        // fast-math. Accumulation order is intentionally different.
        double s0=0.,s1=0.,s2=0.,s3=0.;
        int j=0;
        for(;j+3<p;j+=4) {
            s0+=a[j]*d[j];s1+=a[j+1]*d[j+1];
            s2+=a[j+2]*d[j+2];s3+=a[j+3]*d[j+3];
        }
        v=(s0+s1)+(s2+s3);
        for(;j<p;++j)v+=a[j]*d[j];
        const double t=w[i]*v;
        for(int k=0;k<p;++k)out[k]+=t*a[k];
    }
}

namespace {
double dot(const double* a,const double* b,int p) {
    double s0=0.,s1=0.,s2=0.,s3=0.;int j=0;
    for(;j+3<p;j+=4){s0+=a[j]*b[j];s1+=a[j+1]*b[j+1];s2+=a[j+2]*b[j+2];s3+=a[j+3]*b[j+3];}
    double s=(s0+s1)+(s2+s3);
    for(;j<p;++j)s+=a[j]*b[j];
    return s;
}
void apply_factor(const double* L,const double* r,double* z,int p) {
    for(int i=0;i<p;++i) {
        const auto* l=L+static_cast<std::size_t>(i)*p;
        z[i]=(r[i]-dot(l,z,i))/l[i];
    }
    for(int i=p-1;i>=0;--i) {
        double v=z[i];
        for(int j=i+1;j<p;++j)v-=L[static_cast<std::size_t>(j)*p+i]*z[j];
        z[i]=v/L[static_cast<std::size_t>(i)*p+i];
    }
}
}
// Status >0 is a converged step count, -1 is nonconvergence; zero
// means an already-small gradient. Exact full-row Hessian action.
extern "C" int full_pcg(const double* A,const double* w,const double* pen,
 const double* g,const double* L,int n,int p,int limit,double tol,double* x) {
    std::vector<double> r(g,g+p),z(p),d(p),v(p);
    std::fill_n(x,p,0.);
    if(dot(r.data(),r.data(),p)<=tol*tol)return 0;
    apply_factor(L,r.data(),z.data(),p);d=z;
    double rz=dot(r.data(),z.data(),p);
    for(int j=0;j<limit;++j) {
        hessian_action(A,w,d.data(),pen,n,p,v.data());
        const double den=dot(d.data(),v.data(),p);
        if(!(den>0.)||!std::isfinite(den))return -1;
        const double alpha=rz/den;
        for(int k=0;k<p;++k){x[k]+=alpha*d[k];r[k]-=alpha*v[k];}
        if(dot(r.data(),r.data(),p)<=tol*tol)return j+1;
        apply_factor(L,r.data(),z.data(),p);
        const double next=dot(r.data(),z.data(),p);
        if(!(next>0.)||!std::isfinite(next))return -1;
        const double beta=next/rz;
        for(int k=0;k<p;++k)d[k]=z[k]+beta*d[k];
        rz=next;
    }
    return -1;
}
