// Fused structured evaluation kernels. C ABI, C++17, no external BLAS.
// Keep the established floating point operations; never use fast-math.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <vector>

namespace {
inline double atom(const double* r,const double* q,const double* u,
                   int kind,int a,int b,double t) {
    switch(kind) {
        case 0: return 1.;
        case 1: return u[a];
        case 2: return q[a];
        case 3: return std::max(r[a]-t,0.);
        case 4: return std::max(u[a]-t,0.);
        case 5: return q[a]*q[b];
        case 6: return u[a]*u[b];
        default: return 0.;
    }
}
}
// Write directly to the final matrix, without advanced-indexing copies.
extern "C" void primitive_matrix(const double* R,const double* Q,const double* U,
 const int32_t* rec,const double* cut,int n,int d,int p,int width,double* out) {
    for(int i=0;i<n;++i) {
        const auto base=static_cast<std::size_t>(i)*d;
        auto* z=out+static_cast<std::size_t>(i)*width;
        for(int k=0;k<p;++k) {
            const int32_t* v=rec+4*k;
            z[v[3]]=atom(R+base,Q+base,U+base,v[0],v[1],v[2],cut[k]);
        }
    }
}

// One bin per row and split axis; reuse it across all recipes. Work on
// a tile of recipe columns so the histogram stays cache-sized. No n*p
// design or squared/weighted copies exist. Accumulate in original row
// order within each disjoint bin, as in split_moments.c.
extern "C" void recipe_split(const double* R,const double* Q,const double* U,
 const double* res,const int32_t* rec,const double* thresholds,
 const double* cuts,const int32_t* offsets,int n,int d,int p,
 double* L,double* V,double* h,double* v) {
    const int nc=offsets[d];
    std::vector<int32_t> bin(static_cast<std::size_t>(n)*d,-1);
    for(int i=0;i<n;++i) {
        for(int j=0;j<d;++j) {
            const int a=offsets[j],b=offsets[j+1];
            int t=a;
            while(t<b && R[static_cast<std::size_t>(i)*d+j]>cuts[t])++t;
            if(t<b)bin[static_cast<std::size_t>(i)*d+j]=t;
        }
    }
    constexpr int block=64;
    std::vector<double> left(static_cast<std::size_t>(nc)*block);
    std::vector<double> var(left.size());
    double e[block],s[block];
    for(int lo=0;lo<p;lo+=block) {
        const int w=std::min(block,p-lo);
        std::fill(left.begin(),left.end(),0.);
        std::fill(var.begin(),var.end(),0.);
        for(int i=0;i<n;++i) {
            const auto base=static_cast<std::size_t>(i)*d;
            for(int k=0;k<w;++k) {
                const auto* z=rec+4*(lo+k);
                const double a=atom(R+base,Q+base,U+base,z[0],z[1],z[2],thresholds[lo+k]);
                e[k]=a*res[i];s[k]=a*a;
                h[lo+k]+=e[k];v[lo+k]+=s[k];
            }
            for(int j=0;j<d;++j) {
                const int t=bin[base+j];
                if(t<0)continue;
                auto* l=left.data()+static_cast<std::size_t>(t)*block;
                auto* q=var.data()+static_cast<std::size_t>(t)*block;
                for(int k=0;k<w;++k){l[k]+=e[k];q[k]+=s[k];}
            }
        }
        for(int j=0;j<d;++j) {
            for(int t=offsets[j]+1;t<offsets[j+1];++t) {
                auto* l=left.data()+static_cast<std::size_t>(t)*block;
                auto* q=var.data()+static_cast<std::size_t>(t)*block;
                for(int k=0;k<w;++k){l[k]+=l[k-block];q[k]+=q[k-block];}
            }
        }
        for(int t=0;t<nc;++t) {
            auto off=static_cast<std::size_t>(t)*p+lo;
            std::copy_n(left.data()+static_cast<std::size_t>(t)*block,w,L+off);
            std::copy_n(var.data()+static_cast<std::size_t>(t)*block,w,V+off);
        }
    }
}

// Direct row-major -> weighted column-major BLAS input. One n*p
// allocation instead of an elementwise product followed by a copy.
extern "C" void weighted_transpose(const double* A,const double* sqrtw,
 int n,int p,double* out) {
    constexpr int tile=32;
    for(int i=0;i<n;i+=tile)
        for(int j=0;j<p;j+=tile)
            for(int k=j;k<std::min(p,j+tile);++k)
                for(int r=i;r<std::min(n,i+tile);++r)
                    out[static_cast<std::size_t>(k)*n+r]=A[static_cast<std::size_t>(r)*p+k]*sqrtw[r];
}

// Fused gather, normalized radial weights, and centered local ridge.
// The per-query workspace replaces batch n*k*d temporary arrays.
// Preserve the existing k-specific Gaussian bandwidth and penalty.
extern "C" void linear_bank(const double* A,const double* B,const double* y,
 const double* dist,const int64_t* ix,int n,int K,int d,
 const int64_t* ks,int nk,double* mean,double* linear) {
    // Caller limits d <=12 and K<=64.
    double diff[64*12],z[64*12],r[64],w[64],mu[12],H[144],b[12],u[12];
    for(int i=0;i<n;++i) {
        const auto* query=B+static_cast<std::size_t>(i)*d;
        const auto* dd=dist+static_cast<std::size_t>(i)*K;
        const auto* ii=ix+static_cast<std::size_t>(i)*K;
        for(int t=0;t<K;++t) {
            const auto* a=A+static_cast<std::size_t>(ii[t])*d;
            r[t]=y[ii[t]];
            for(int j=0;j<d;++j)diff[t*d+j]=a[j]-query[j];
        }
        for(int s=0;s<nk;++s) {
            const int k=static_cast<int>(ks[s]);
            const double h=std::max(dd[k-1],1e-8);
            double sum=0.;
            for(int t=0;t<k;++t) {
                const double x=dd[t]/h;
                w[t]=std::exp(-2.*(x*x));sum+=w[t];
                for(int j=0;j<d;++j)z[t*d+j]=diff[t*d+j]/h;
            }
            std::fill_n(mu,d,0.);std::fill_n(H,d*d,0.);std::fill_n(b,d,0.);
            double ym=0.;
            for(int t=0;t<k;++t) {
                w[t]/=sum;ym+=w[t]*r[t];
                for(int j=0;j<d;++j)mu[j]+=w[t]*z[t*d+j];
            }
            for(int t=0;t<k;++t) {
                for(int j=0;j<d;++j)u[j]=z[t*d+j]-mu[j];
                const double rr=w[t]*(r[t]-ym);
                for(int j=0;j<d;++j) {
                    b[j]+=u[j]*rr;
                    const double q=w[t]*u[j];
                    for(int l=0;l<=j;++l)H[j*d+l]+=q*u[l];
                }
            }
            for(int j=0;j<d;++j)H[j*d+j]+=.05;
            for(int j=0;j<d;++j) {
                double v=H[j*d+j];
                for(int l=0;l<j;++l)v-=H[j*d+l]*H[j*d+l];
                H[j*d+j]=std::sqrt(std::max(v,1e-30));
                for(int a=j+1;a<d;++a) {
                    v=H[a*d+j];
                    for(int l=0;l<j;++l)v-=H[a*d+l]*H[j*d+l];
                    H[a*d+j]=v/H[j*d+j];
                }
            }
            for(int j=0;j<d;++j) {
                double v=b[j];
                for(int l=0;l<j;++l)v-=H[j*d+l]*b[l];
                b[j]=v/H[j*d+j];
            }
            for(int j=d-1;j>=0;--j) {
                double v=b[j];
                for(int l=j+1;l<d;++l)v-=H[l*d+j]*b[l];
                b[j]=v/H[j*d+j];
            }
            double pred=ym;
            for(int j=0;j<d;++j)pred-=mu[j]*b[j];
            mean[static_cast<std::size_t>(s)*n+i]=ym;
            linear[static_cast<std::size_t>(s)*n+i]=pred;
        }
    }
}

// Column-major bin coordinates; each candidate reads one or two
// contiguous columns. Reuse quantization and avoid per-candidate IDs.
extern "C" void histogram_moments(const int32_t* bins,const double* r,
 const double* w,const int32_t* axes,int n,int k,int count,int size,
 double* g,double* h) {
    for(int c=0;c<count;++c) {
        const auto* a=bins+static_cast<std::size_t>(axes[2*c])*n;
        const int j=axes[2*c+1];
        auto* G=g+static_cast<std::size_t>(c)*size;
        auto* H=h+static_cast<std::size_t>(c)*size;
        if(j<0) {
            for(int i=0;i<n;++i){G[a[i]]+=r[i];H[a[i]]+=w[i];}
        } else {
            const auto* b=bins+static_cast<std::size_t>(j)*n;
            for(int i=0;i<n;++i){const int t=k*a[i]+b[i];G[t]+=r[i];H[t]+=w[i];}
        }
    }
}

// Fold order is fixed by the caller. Accumulate the two independent
// residual sums and counts without constructing pair-ID or fold copies.
extern "C" void fold_moments(const int32_t* bins,const double* r,
 const int32_t* axes,int n,int n0,int k,int count,int size,
 double* g0,double* g1,double* c0,double* c1) {
    for(int c=0;c<count;++c) {
        const auto* a=bins+static_cast<std::size_t>(axes[2*c])*n;
        const int j=axes[2*c+1];
        auto* G0=g0+static_cast<std::size_t>(c)*size;
        auto* G1=g1+static_cast<std::size_t>(c)*size;
        auto* C0=c0+static_cast<std::size_t>(c)*size;
        auto* C1=c1+static_cast<std::size_t>(c)*size;
        if(j<0) {
            for(int i=0;i<n0;++i){G0[a[i]]+=r[i];C0[a[i]]+=1.;}
            for(int i=n0;i<n;++i){G1[a[i]]+=r[i];C1[a[i]]+=1.;}
        } else {
            const auto* b=bins+static_cast<std::size_t>(j)*n;
            for(int i=0;i<n0;++i){const int t=k*a[i]+b[i];G0[t]+=r[i];C0[t]+=1.;}
            for(int i=n0;i<n;++i){const int t=k*a[i]+b[i];G1[t]+=r[i];C1[t]+=1.;}
        }
    }
}

// Stage212: sparse local spline sufficient statistics. Every row has
// exactly two (univariate) or four (tensor) nonzero basis coefficients.
extern "C" void spline_moments212(const double* t, const double* u,
    const double* r, int n, int k, int outputs, int tensor,
    double* G, double* H) {
    const int p=tensor?k*k:k;
    for(int i=0;i<n;++i) {
        const double z=std::min(1.,std::max(0.,t[i]))*(k-1);
        const int a=std::min(static_cast<int>(z),k-2);
        const double s=z-a;
        int ix[4]={a,a+1,0,0};
        double w[4]={1.-s,s,0.,0.};
        int m=2;
        if(tensor) {
            const double v=std::min(1.,std::max(0.,u[i]))*(k-1);
            const int b=std::min(static_cast<int>(v),k-2);
            const double h=v-b;
            const int j=a*k+b;
            ix[0]=j;ix[1]=j+1;ix[2]=j+k;ix[3]=j+k+1;
            w[0]=(1.-s)*(1.-h);w[1]=(1.-s)*h;
            w[2]=s*(1.-h);w[3]=s*h;m=4;
        }
        for(int j=0;j<m;++j) {
            for(int l=0;l<m;++l) G[ix[j]*p+ix[l]]+=w[j]*w[l];
            for(int o=0;o<outputs;++o) H[ix[j]*outputs+o]+=w[j]*r[i*outputs+o];
        }
    }
}

extern "C" void multi_pair_scores212(const int32_t* bins,const double* r,
    const int32_t* pairs,int n,int d,int outputs,int count,double* score) {
    std::vector<double> sums(25*outputs);
    for(int l=0;l<count;++l) {
        std::fill(sums.begin(),sums.end(),0.);
        double mass[25]={};
        const int a=pairs[2*l],b=pairs[2*l+1];
        for(int i=0;i<n;++i) {
            const int cell=5*bins[i*d+a]+bins[i*d+b];
            mass[cell]+=1.;
            for(int o=0;o<outputs;++o) sums[cell*outputs+o]+=r[i*outputs+o];
        }
        double total=0.;
        for(int j=0;j<25;++j) for(int o=0;o<outputs;++o) {
            const double x=sums[j*outputs+o];
            total+=x*x/(mass[j]+.5);
        }
        score[l]=total;
    }
}

// Stage214: a signed row-bucket sketch and exact response moments.
// Each candidate is evaluated in a register and immediately reduced;
// no pool-by-candidate design is written to memory.
extern "C" void bucket_design214(const double* A,const int32_t* ids,
    const double* sign,int n,int p,int b,double* out) {
    for(int i=0;i<n;++i) {
        const int j=ids[i];
        if(j<0 || j>=b) continue;
        for(int l=0;l<p;++l) out[j*p+l]+=sign[i]*A[i*p+l];
    }
}

namespace {
inline double recipe214(const double* R,const double* Q,const double* U,
    const double* T,const int32_t* a,const double* p,const double* coeff,
    int i,int d) {
    const int kind=a[0],j=a[1],z=a[2],s=a[3],off=a[4];
    double f=0.;
    if(kind==6) f=1.;
    else if(kind==7) f=U[i*d+j];
    else if(kind==8) f=Q[i*d+j];
    else if(kind==0) f=std::max(R[i*d+j]-p[0],0.);
    else if(kind==1) f=Q[i*d+j]*Q[i*d+z];
    else if(kind==2 || kind==3) {
        const double* V=kind==2?R:T;
        const double x=std::min(1.,std::max(0.,V[i*d+j]))*(s-1);
        const double y=std::min(1.,std::max(0.,V[i*d+z]))*(s-1);
        const int u=std::min(static_cast<int>(x),s-2),v=std::min(static_cast<int>(y),s-2);
        const double dx=x-u,dy=y-v;
        const double* c=coeff+off+u*s+v;
        f=(1-dx)*(1-dy)*c[0]+(1-dx)*dy*c[1]+dx*(1-dy)*c[s]+dx*dy*c[s+1];
        f=std::min(8.,std::max(-8.,(f-p[1])/p[2]));
    } else if(kind==4 || kind==5) {
        const double x0=(kind==4?Q:U)[i*d+j];
        const double x=std::min(1.,std::max(0.,(x0-p[0])/(p[1]-p[0])))*(s-1);
        const int u=std::min(static_cast<int>(x),s-2);
        const double dx=x-u;
        const double* c=coeff+off;
        f=(1-dx)*c[u]+dx*c[u+1];
        f=std::min(8.,std::max(-8.,(f-p[2])/c[s]));
    }
    return f;
}
}

extern "C" void bucket_candidates214(const double* R,const double* Q,
    const double* U,const double* T,const int32_t* rec,const double* par,
    const double* coeff,const int32_t* ids,const double* sign,const double* r,
    int n,int d,int q,int k,int b,double* out,double* diag,double* h) {
    for(int i=0;i<n;++i) {
        const int id=ids[i];
        if(id<0 || id>=b) continue;
        const double* rr=r+i*k;
        for(int l=0;l<q;++l) {
            const int32_t* a=rec+5*l;const double* p=par+3*l;
            const double f=recipe214(R,Q,U,T,a,p,coeff,i,d);
            out[id*q+l]+=sign[i]*f;
            diag[l]+=f*f;
            for(int o=0;o<k;++o) h[l*k+o]+=f*rr[o];
        }
    }
}

// Fuse sparse spline shape moments and the signed support-bucket map.
// Contraction with learned coefficients happens after the scan.
extern "C" void spline_bucket_moments214(const double* t,const double* u,
    const double* r,const int32_t* ids,const double* sign,
    int n,int k,int outputs,int tensor,int b,double* G,double* H,double* S) {
    const int p=tensor?k*k:k;
    for(int i=0;i<n;++i) {
        const double z=std::min(1.,std::max(0.,t[i]))*(k-1);
        const int a=std::min(static_cast<int>(z),k-2);
        const double s=z-a;
        int ix[4]={a,a+1,0,0};double w[4]={1.-s,s,0.,0.};int m=2;
        if(tensor) {
            const double v=std::min(1.,std::max(0.,u[i]))*(k-1);
            const int j=std::min(static_cast<int>(v),k-2);
            const double h=v-j;const int l=a*k+j;
            ix[0]=l;ix[1]=l+1;ix[2]=l+k;ix[3]=l+k+1;
            w[0]=(1.-s)*(1.-h);w[1]=(1.-s)*h;
            w[2]=s*(1.-h);w[3]=s*h;m=4;
        }
        const int id=ids[i];
        if(id<0 || id>=b) continue;
        for(int j=0;j<m;++j) {
            S[id*p+ix[j]]+=sign[i]*w[j];
            for(int l=0;l<m;++l) G[ix[j]*p+ix[l]]+=w[j]*w[l];
            for(int o=0;o<outputs;++o) H[ix[j]*outputs+o]+=w[j]*r[i*outputs+o];
        }
    }
}

// Compile the accepted mixed dictionary once, then render each fit
// block without individual Python recipe evaluation or extra copies.
extern "C" void mixed_matrix214(const double* R,const double* Q,
    const double* U,const double* T,const int32_t* rec,const double* par,
    const double* coeff,int n,int d,int q,double* out) {
    for(int i=0;i<n;++i) for(int l=0;l<q;++l)
        out[i*q+l]=recipe214(R,Q,U,T,rec+5*l,par+3*l,coeff,i,d);
}

// Stage216: the coarse raw-knot grid is a subset of the fine CDF grid.
// Search the fine interval once, then evaluate both interpolants and
// render accepted recipes in the same row-local coordinate workspace.
namespace {
inline void nested_coordinates217(const double* xrow,const double* lo,
    const double* scale,const double* fx,const double* fy,const double* cx,
    const double* cy,const int32_t* fs,const int32_t* cs,const int32_t* map,
    int d,double* R,double* Q,double* U,double* T) {
    for(int j=0;j<d;++j) {
        const double x=xrow[j];
        const int f0=fs[j],f1=fs[j+1]-1,c0=cs[j],c1=cs[j+1]-1;
        if(x<=fx[f0]) {R[j]=fy[f0];T[j]=cy[c0];}
        else if(x>=fx[f1]) {R[j]=fy[f1];T[j]=cy[c1];}
        else {
            int l=f0,h=f1;
            while(h-l>1) {
                const int m=l+(h-l)/2;
                if(x<fx[m]) h=m; else l=m;
            }
            R[j]=fy[l]+(x-fx[l])*((fy[l+1]-fy[l])/(fx[l+1]-fx[l]));
            const int a=map[l];
            if(c1==c0) T[j]=cy[c0];
            else T[j]=cy[a]+(x-cx[a])*((cy[a+1]-cy[a])/(cx[a+1]-cx[a]));
        }
        Q[j]=2*R[j]-1;
        U[j]=2*std::min(1.5,std::max(-.5,(x-lo[j])/scale[j]))-1;
    }
}
}

extern "C" void nested_render216(const double* X,const double* lo,
    const double* scale,const double* fx,const double* fy,const double* cx,
    const double* cy,const int32_t* fs,const int32_t* cs,const int32_t* map,
    const int32_t* rec,const double* par,const double* coeff,
    int n,int d,int q,double* out) {
    if(d<1 || d>64) return;
    double R[64],Q[64],U[64],T[64];
    for(int i=0;i<n;++i) {
        nested_coordinates217(X+i*d,lo,scale,fx,fy,cx,cy,fs,cs,map,d,R,Q,U,T);
        for(int l=0;l<q;++l)
            out[i*q+l]=recipe214(R,Q,U,T,rec+5*l,par+3*l,coeff,0,d);
    }
}

// Stage217 cheap exact per-node curvature diagonal and response.
extern "C" void node_moments217(const double* t,const double* u,
    const double* r,int n,int k,int outputs,int tensor,double* diag,double* H) {
    for(int i=0;i<n;++i) {
        const double z=std::min(1.,std::max(0.,t[i]))*(k-1);
        const int a=std::min(static_cast<int>(z),k-2);
        const double s=z-a;
        int ix[4]={a,a+1,0,0};double w[4]={1.-s,s,0.,0.};int m=2;
        if(tensor) {
            const double v=std::min(1.,std::max(0.,u[i]))*(k-1);
            const int b=std::min(static_cast<int>(v),k-2);
            const double h=v-b;const int j=a*k+b;
            ix[0]=j;ix[1]=j+1;ix[2]=j+k;ix[3]=j+k+1;
            w[0]=(1.-s)*(1.-h);w[1]=(1.-s)*h;w[2]=s*(1.-h);w[3]=s*h;m=4;
        }
        for(int j=0;j<m;++j) {
            diag[ix[j]]+=w[j]*w[j];
            for(int o=0;o<outputs;++o) H[ix[j]*outputs+o]+=w[j]*r[i*outputs+o];
        }
    }
}

// Stage217 restricted support sketch: compute only shortlisted atoms.
extern "C" void node_sketch217(const double* t,const double* u,
    const int32_t* ids,const double* sign,const int32_t* map,
    int n,int k,int tensor,int b,int q,double* S) {
    for(int i=0;i<n;++i) {
        const int id=ids[i];if(id<0 || id>=b) continue;
        const double z=std::min(1.,std::max(0.,t[i]))*(k-1);
        const int a=std::min(static_cast<int>(z),k-2);
        const double s=z-a;
        int ix[4]={a,a+1,0,0};double w[4]={1.-s,s,0.,0.};int m=2;
        if(tensor) {
            const double v=std::min(1.,std::max(0.,u[i]))*(k-1);
            const int j=std::min(static_cast<int>(v),k-2);
            const double h=v-j;const int l=a*k+j;
            ix[0]=l;ix[1]=l+1;ix[2]=l+k;ix[3]=l+k+1;
            w[0]=(1.-s)*(1.-h);w[1]=(1.-s)*h;w[2]=s*(1.-h);w[3]=s*h;m=4;
        }
        for(int j=0;j<m;++j) {
            const int col=map[ix[j]];
            if(col>=0 && col<q) S[id*q+col]+=sign[i]*w[j];
        }
    }
}

// Render only the dense global block; accumulate the cross/local
// blocks from active local nodes, sharing the original coordinates.
// All selected local hats are canonical and unclipped.
extern "C" void nested_local217(const double* X,const double* Y,
    const double* lo,const double* scale,const double* fx,const double* fy,
    const double* cx,const double* cy,const int32_t* fs,const int32_t* cs,
    const int32_t* map,const int32_t* rec,const double* par,const double* coeff,
    const int32_t* groups,const int32_t* localmap,const double* weight,
    int n,int d,int p,int q,int outputs,int ng,double* A,
    double* cross,double* D,double* H,double* count) {
    if(d<1 || d>64 || q<1 || q>64) return;
    double R[64],Q[64],U[64],T[64];
    for(int i=0;i<n;++i) {
        nested_coordinates217(X+i*d,lo,scale,fx,fy,cx,cy,fs,cs,map,d,R,Q,U,T);
        double* a=A+i*p;const double* y=Y+i*outputs;
        for(int l=0;l<p;++l) a[l]=recipe214(R,Q,U,T,rec+5*l,par+3*l,coeff,0,d);
        int ids[64],num=0;double v[64];
        for(int g=0;g<ng;++g) {
            const int32_t* z=groups+5*g;
            const int coord=z[0],j=z[1],other=z[2],k=z[3],off=z[4];
            const double* V=coord==0?R:(coord==1?Q:(coord==2?U:T));
            double t=V[j];
            if(other<0) t=coord==1?(t+1)*.5:(t+2)*.25;
            t=std::min(1.,std::max(0.,t))*(k-1);
            const int h=std::min(static_cast<int>(t),k-2);
            const double s=t-h;
            int ix[4]={h,h+1,0,0};double w[4]={1-s,s,0.,0.};int m=2;
            if(other>=0) {
                const double y0=std::min(1.,std::max(0.,V[other]))*(k-1);
                const int j0=std::min(static_cast<int>(y0),k-2);
                const double u=y0-j0;const int l=h*k+j0;
                ix[0]=l;ix[1]=l+1;ix[2]=l+k;ix[3]=l+k+1;
                w[0]=(1-s)*(1-u);w[1]=(1-s)*u;w[2]=s*(1-u);w[3]=s*u;m=4;
            }
            for(int j0=0;j0<m;++j0) {
                const int h0=off+ix[j0];const int col=localmap[h0];
                if(col>=0 && col<q && w[j0]!=0. && num<64) {
                    ids[num]=col;v[num]=w[j0]*weight[h0];++num;
                }
            }
        }
        count[0]+=num;
        for(int l=0;l<num;++l) {
            const int j=ids[l];const double w=v[l];
            double* c=cross+j*p;
            for(int t=0;t<p;++t)c[t]+=w*a[t];
            for(int t=0;t<num;++t)D[j*q+ids[t]]+=w*v[t];
            for(int t=0;t<outputs;++t)H[j*outputs+t]+=w*y[t];
        }
    }
}

// Stage217 exact two nested resolutions, reusing the fine-grid lookup.
extern "C" void nested_node_moments217(const double* t,const double* u,
    const double* r,int n,int coarse,int outputs,int tensor,double* diag,double* H) {
    const int fine=2*coarse-1;
    const int a0=tensor?coarse*coarse:coarse;
    for(int i=0;i<n;++i) {
        const double x=std::min(1.,std::max(0.,t[i]))*(fine-1);
        const double y=tensor?std::min(1.,std::max(0.,u[i]))*(fine-1):0.;
        for(int level=0;level<2;++level) {
            const int k=level?fine:coarse,off=level?a0:0;
            const double z=level?x:x*.5,v=level?y:y*.5;
            const int a=std::min(static_cast<int>(z),k-2);
            const double s=z-a;
            int ix[4]={a,a+1,0,0};double w[4]={1.-s,s,0.,0.};int m=2;
            if(tensor) {
                const int b=std::min(static_cast<int>(v),k-2);
                const double h=v-b;const int j=a*k+b;
                ix[0]=j;ix[1]=j+1;ix[2]=j+k;ix[3]=j+k+1;
                w[0]=(1.-s)*(1.-h);w[1]=(1.-s)*h;w[2]=s*(1.-h);w[3]=s*h;m=4;
            }
            for(int j=0;j<m;++j) {
                const int l=off+ix[j];diag[l]+=w[j]*w[j];
                for(int o=0;o<outputs;++o) H[l*outputs+o]+=w[j]*r[i*outputs+o];
            }
        }
    }
}
