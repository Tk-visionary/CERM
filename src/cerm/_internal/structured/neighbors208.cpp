// Shared nearest-neighbor geometry and exact bandwidth-specific local
// moments. Local compilation, no external libraries or fast-math.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>
#include <cstddef>

namespace {
struct Node {
    int begin,end,left=-1,right=-1,axis=0;
    double split=0.;
};
struct Hit {
    double dist;
    int64_t id;
    bool operator<(const Hit& o) const {
        return dist<o.dist || (dist==o.dist && id<o.id);
    }
};
struct Tree {
    int d,leaf,e;
    const double* A;
    const double* E;
    std::vector<int64_t> perm;
    std::vector<Node> nodes;
    std::vector<double> boxes;
    std::vector<double> points,extra_boxes,extras;
    Tree(const double* a,int n,int width,int ls,const double* extra=nullptr,int extra_width=0)
      :d(width),leaf(ls),e(extra_width),A(a),E(extra),perm(n) {
        std::iota(perm.begin(),perm.end(),0);
        nodes.reserve(2*(n/leaf+1)*2);
        boxes.reserve(static_cast<size_t>(2*d)*nodes.capacity());
        extra_boxes.reserve(static_cast<size_t>(2*e)*nodes.capacity());
        build(0,n);
        points.resize(static_cast<size_t>(n)*d);
        extras.resize(static_cast<size_t>(n)*e);
        for(int i=0;i<n;++i) {
            std::copy_n(A+perm[i]*d,d,points.data()+static_cast<size_t>(i)*d);
            if(e)std::copy_n(E+perm[i]*e,e,extras.data()+static_cast<size_t>(i)*e);
        }
    }
    int build(int lo,int hi) {
        int id=static_cast<int>(nodes.size());nodes.push_back({lo,hi});
        size_t off=boxes.size();boxes.resize(off+2*d);
        double* mn=boxes.data()+off;double* mx=mn+d;
        std::copy_n(A+perm[lo]*d,d,mn);std::copy_n(mn,d,mx);
        for(int i=lo+1;i<hi;++i) {
            const double* a=A+perm[i]*d;
            for(int j=0;j<d;++j){mn[j]=std::min(mn[j],a[j]);mx[j]=std::max(mx[j],a[j]);}
        }
        if(e) {
            size_t eo=extra_boxes.size();extra_boxes.resize(eo+2*e);
            double* l=extra_boxes.data()+eo;double* r=l+e;
            std::copy_n(E+perm[lo]*e,e,l);std::copy_n(l,e,r);
            for(int i=lo+1;i<hi;++i) {
                const double* v=E+perm[i]*e;
                for(int j=0;j<e;++j){l[j]=std::min(l[j],v[j]);r[j]=std::max(r[j],v[j]);}
            }
        }
        if(hi-lo<=leaf)return id;
        int axis=0;
        for(int j=1;j<d;++j)if(mx[j]-mn[j]>mx[axis]-mn[axis])axis=j;
        if(mx[axis]==mn[axis])return id;
        int mid=lo+(hi-lo)/2;
        std::nth_element(perm.begin()+lo,perm.begin()+mid,perm.begin()+hi,
            [&](int64_t i,int64_t j){double x=A[i*d+axis],y=A[j*d+axis];return x<y || (x==y && i<j);});
        double split=A[perm[mid]*d+axis];
        int l=build(lo,mid),r=build(mid,hi);
        nodes[id].left=l;nodes[id].right=r;nodes[id].axis=axis;nodes[id].split=split;
        return id;
    }
    unsigned active(int id,const double* q,const double* weight,
                    const std::array<std::vector<Hit>,2>& heap,int k,double fac,unsigned mask) const {
        const double* mn=boxes.data()+static_cast<size_t>(id)*2*d;
        const double* mx=mn+d;
        double a=0.,b=0.;
        for(int j=0;j<d;++j) {
            double z=std::max(0.,std::max(mn[j]-q[j],q[j]-mx[j]));
            double zz=z*z;a+=zz;b+=zz*weight[j];
        }
        // Roundoff slack is conservative for exact mode.
        if((mask&1)&&heap[0].size()==static_cast<size_t>(k)&&a>fac*heap[0].front().dist+1e-14*(1.+a))mask&=~1u;
        if((mask&2)&&heap[1].size()==static_cast<size_t>(k)&&b>fac*heap[1].front().dist+1e-14*(1.+b))mask&=~2u;
        return mask;
    }
    static void put(std::vector<Hit>& h,Hit z,int k) {
        if(h.size()<static_cast<size_t>(k)){h.push_back(z);std::push_heap(h.begin(),h.end());}
        else if(z<h.front()){std::pop_heap(h.begin(),h.end());h.back()=z;std::push_heap(h.begin(),h.end());}
    }
    void walk(int id,const double* q,const double* w,int k,double fac,unsigned mask,
              std::array<std::vector<Hit>,2>& heap,int64_t& scans,int64_t& both,int64_t& visits) const {
        ++visits;
        mask=active(id,q,w,heap,k,fac,mask);
        if(!mask)return;
        const auto& u=nodes[id];
        if(u.left<0) {
            scans+=u.end-u.begin;
            if(mask==3)both+=u.end-u.begin;
            if(mask==3) {
                for(int i=u.begin;i<u.end;++i) {
                    const double* a=points.data()+static_cast<size_t>(i)*d;
                    double da=0.,db=0.;
                    for(int j=0;j<d;++j){double t=a[j]-q[j];double s=t*t;da+=s;db+=s*w[j];}
                    put(heap[0],{da,perm[i]},k);put(heap[1],{db,perm[i]},k);
                }
            } else if(mask&1) {
                for(int i=u.begin;i<u.end;++i) {
                    const double* a=points.data()+static_cast<size_t>(i)*d;double v=0.;
                    for(int j=0;j<d;++j){double t=a[j]-q[j];v+=t*t;}
                    put(heap[0],{v,perm[i]},k);
                }
            } else {
                for(int i=u.begin;i<u.end;++i) {
                    const double* a=points.data()+static_cast<size_t>(i)*d;double v=0.;
                    for(int j=0;j<d;++j){double t=a[j]-q[j];v+=(t*t)*w[j];}
                    put(heap[1],{v,perm[i]},k);
                }
            }
            return;
        }
        int l=u.left,r=u.right;
        if(q[u.axis]>u.split)std::swap(l,r);
        walk(l,q,w,k,fac,mask,heap,scans,both,visits);
        walk(r,q,w,k,fac,mask,heap,scans,both,visits);
    }
    void walk3(int id,const double* q,const double* qe,const double* w,double rawfactor,
               int k,double fac,unsigned mask,std::array<std::vector<Hit>,3>& heap,
               int64_t& scans,int64_t& shared,int64_t& visits,int64_t& total) const {
        ++visits;
        const double* mn=boxes.data()+static_cast<size_t>(id)*2*d;
        const double* mx=mn+d;
        double a=0.,b=0.;
        for(int j=0;j<d;++j) {
            const double z=std::max(0.,std::max(mn[j]-q[j],q[j]-mx[j]));
            const double zz=z*z;a+=zz;b+=zz*w[j];
        }
        double c=a*rawfactor;
        if(mask&4) {
            const double* lo=extra_boxes.data()+static_cast<size_t>(id)*2*e;
            const double* hi=lo+e;
            for(int j=0;j<e;++j){double z=std::max(0.,std::max(lo[j]-qe[j],qe[j]-hi[j]));c+=z*z;}
        }
        const double values[3]={a,b,c};
        for(int j=0;j<3;++j)if((mask&(1u<<j))&&heap[j].size()==static_cast<size_t>(k)&&
            values[j]>fac*heap[j].front().dist+1e-14*(1.+values[j]))mask&=~(1u<<j);
        if(!mask)return;
        const auto& u=nodes[id];
        if(u.left<0) {
            const int count=((mask&1)!=0)+((mask&2)!=0)+((mask&4)!=0);
            scans+=u.end-u.begin;total+=(u.end-u.begin)*count;
            if(count>1)shared+=u.end-u.begin;
            for(int i=u.begin;i<u.end;++i) {
                const double* p=points.data()+static_cast<size_t>(i)*d;
                double da=0.,db=0.;
                for(int j=0;j<d;++j){double t=p[j]-q[j];double s=t*t;da+=s;db+=s*w[j];}
                if(mask&1)put(heap[0],{da,perm[i]},k);
                if(mask&2)put(heap[1],{db,perm[i]},k);
                if(mask&4) {
                    double dc=da*rawfactor;
                    const double* z=extras.data()+static_cast<size_t>(i)*e;
                    for(int j=0;j<e;++j){double t=z[j]-qe[j];dc+=t*t;}
                    put(heap[2],{dc,perm[i]},k);
                }
            }
            return;
        }
        int l=u.left,r=u.right;
        if(q[u.axis]>u.split)std::swap(l,r);
        walk3(l,q,qe,w,rawfactor,k,fac,mask,heap,scans,shared,visits,total);
        walk3(r,q,qe,w,rawfactor,k,fac,mask,heap,scans,shared,visits,total);
    }

};
void solve(double* H,double* b,int d) {
    for(int j=0;j<d;++j) {
        double v=H[j*d+j];for(int l=0;l<j;++l)v-=H[j*d+l]*H[j*d+l];
        H[j*d+j]=std::sqrt(std::max(v,1e-30));
        for(int a=j+1;a<d;++a) {
            v=H[a*d+j];for(int l=0;l<j;++l)v-=H[a*d+l]*H[j*d+l];
            H[a*d+j]=v/H[j*d+j];
        }
    }
    for(int j=0;j<d;++j){double v=b[j];for(int l=0;l<j;++l)v-=H[j*d+l]*b[l];b[j]=v/H[j*d+j];}
    for(int j=d-1;j>=0;--j){double v=b[j];for(int l=j+1;l<d;++l)v-=H[l*d+j]*b[l];b[j]=v/H[j*d+j];}
}
}
// One shared donor partition; one scan of each visited leaf when
// both diagonal metrics are active. Distances under the scaled metric
// are algebraically identical to Euclidean distance on scaled inputs.
extern "C" void dual_query(const double* A,const double* B,const double* w,
 int n,int m,int d,int k,int leaf,double eps,double* dist,int64_t* ix,int64_t* diag) {
    Tree tree(A,n,d,leaf);
    std::array<std::vector<Hit>,2> heap;
    for(auto& h:heap)h.reserve(k);
    double fac=1./((1.+eps)*(1.+eps));
    int64_t scans=0,both=0,visits=0;
    for(int i=0;i<m;++i) {
        for(auto& h:heap)h.clear();
        tree.walk(0,B+static_cast<size_t>(i)*d,w,k,fac,3,heap,scans,both,visits);
        for(int j=0;j<2;++j) {
            std::sort(heap[j].begin(),heap[j].end());
            for(int z=0;z<k;++z) {
                size_t off=(static_cast<size_t>(j)*m+i)*k+z;
                dist[off]=std::sqrt(heap[j][z].dist);ix[off]=heap[j][z].id;
            }
        }
    }
    diag[0]=scans;diag[1]=both;diag[2]=visits;diag[3]=tree.nodes.size();
}


// Learned metric = raw squared distance/d plus squared latent distance.
// Same donor partition and base-coordinate distance arithmetic as the
// raw and variogram metrics; all heaps and pruning decisions separate.
extern "C" void triple_query(const double* A,const double* B,const double* w,
 const double* E,const double* F,int n,int m,int d,int e,int k,int leaf,double eps,
 double* dist,int64_t* ix,int64_t* diag) {
    Tree tree(A,n,d,leaf,E,e);
    std::array<std::vector<Hit>,3> heap;
    for(auto& h:heap)h.reserve(k);
    double fac=1./((1.+eps)*(1.+eps));
    int64_t scans=0,shared=0,visits=0,total=0;
    for(int i=0;i<m;++i) {
        for(auto& h:heap)h.clear();
        tree.walk3(0,B+static_cast<size_t>(i)*d,F+static_cast<size_t>(i)*e,w,
                   1./d,k,fac,7,heap,scans,shared,visits,total);
        for(int j=0;j<3;++j) {
            std::sort(heap[j].begin(),heap[j].end());
            for(int z=0;z<k;++z) {
                size_t off=(static_cast<size_t>(j)*m+i)*k+z;
                dist[off]=std::sqrt(heap[j][z].dist);ix[off]=heap[j][z].id;
            }
        }
    }
    diag[0]=scans;diag[1]=shared;diag[2]=visits;diag[3]=tree.nodes.size();diag[4]=total;
}

namespace {
// Independent eight-lane accumulators: vectorizable reduction without
// fast-math, with a scalar tail for non-power-of-two neighbor counts.
inline double dot_prefix(const double* a,const double* b,int n) {
    double acc[8]={};int t=0;
    for(;t+8<=n;t+=8)
        for(int j=0;j<8;++j)acc[j]+=a[t+j]*b[t+j];
    double v=(acc[0]+acc[1])+(acc[2]+acc[3])+(acc[4]+acc[5])+(acc[6]+acc[7]);
    for(;t<n;++t)v+=a[t]*b[t];
    return v;
}
}
// Alternative layout: one contiguous vector of donor-wise products for
// each coordinate pair, reused in all bandwidth-specific dot products.
// No large packed outer-product matrix is materialized.
extern "C" void shared_dots(const double* A,const double* B,const double* y,
 const double* dist,const int64_t* ix,int n,int K,int d,
 const int64_t* ks,int nk,double* mean,double* linear) {
    alignas(64) double z[32][64],r[64],w[8][64],product[64],h[8],m[8][32],
                       yr[8],rhs[8][32],gram[8][1024];
    for(int i=0;i<n;++i) {
        const auto* q=B+static_cast<size_t>(i)*d;
        const auto* dd=dist+static_cast<size_t>(i)*K;
        const auto* ii=ix+static_cast<size_t>(i)*K;
        const double scale=std::max(dd[K-1],1e-8);
        for(int t=0;t<K;++t) {
            const auto* a=A+ii[t]*d;r[t]=y[ii[t]];
            for(int j=0;j<d;++j)z[j][t]=(a[j]-q[j])/scale;
        }
        for(int k=0;k<nk;++k) {
            h[k]=std::max(dd[ks[k]-1],1e-8);double s=0.;
            for(int t=0;t<ks[k];++t){double v=dd[t]/h[k];w[k][t]=std::exp(-2.*(v*v));s+=w[k][t];}
            for(int t=0;t<ks[k];++t)w[k][t]/=s;
            yr[k]=dot_prefix(w[k],r,ks[k]);
        }
        for(int j=0;j<d;++j) {
            for(int t=0;t<K;++t)product[t]=z[j][t]*r[t];
            for(int k=0;k<nk;++k) {
                m[k][j]=dot_prefix(w[k],z[j],ks[k]);
                rhs[k][j]=(dot_prefix(w[k],product,ks[k])-m[k][j]*yr[k])*(scale/h[k]);
            }
            for(int l=0;l<=j;++l) {
                for(int t=0;t<K;++t)product[t]=z[j][t]*z[l][t];
                // m for coordinate l has already been evaluated.
                for(int k=0;k<nk;++k) {
                    double v=scale/h[k];
                    gram[k][j*d+l]=(dot_prefix(w[k],product,ks[k])-m[k][j]*m[k][l])*(v*v);
                }
            }
            for(int k=0;k<nk;++k)gram[k][j*d+j]+=.05;
        }
        for(int k=0;k<nk;++k) {
            solve(gram[k],rhs[k],d);double v=yr[k];
            for(int j=0;j<d;++j)v-=m[k][j]*(scale/h[k])*rhs[k][j];
            mean[static_cast<size_t>(k)*n+i]=yr[k];
            linear[static_cast<size_t>(k)*n+i]=v;
        }
    }
}

// Fused family search -> local moment solve. Keep only one query's
// neighbor arrays. The output holds two predictions per k and metric,
// not all donor IDs/distances for all validation rows.
extern "C" void family_bank(const double* A,const double* B,const double* w,
 const double* V,const double* W,const double* L,const double* M,
 const double* E,const double* F,const double* r,
 int n,int m,int d,int e,int k,int leaf,double eps,
 const int64_t* ks,int nk,double* mean,double* linear,int64_t* diag) {
    Tree tree(A,n,d,leaf,E,e);
    std::array<std::vector<Hit>,2> h2;
    std::array<std::vector<Hit>,3> h3;
    for(auto& h:h2)h.reserve(k);
    for(auto& h:h3)h.reserve(k);
    const int count=e?3:2;
    const double fac=1./((1.+eps)*(1.+eps));
    int64_t scans=0,shared=0,visits=0,total=0;
    double ds[64],mu[8],lin[8];int64_t ix[64];
    const double* donors[3]={A,V,L};
    const double* queries[3]={B,W,M};
    const int widths[3]={d,d,d+e};
    for(int i=0;i<m;++i) {
        const auto* q=B+static_cast<size_t>(i)*d;
        if(e) {
            for(auto& h:h3)h.clear();
            tree.walk3(0,q,F+static_cast<size_t>(i)*e,w,1./d,k,fac,7,h3,scans,shared,visits,total);
        } else {
            for(auto& h:h2)h.clear();
            tree.walk(0,q,w,k,fac,3,h2,scans,shared,visits);
        }
        for(int j=0;j<count;++j) {
            auto& h=e?h3[j]:h2[j];
            std::sort(h.begin(),h.end());
            for(int t=0;t<k;++t){ds[t]=std::sqrt(h[t].dist);ix[t]=h[t].id;}
            shared_dots(donors[j],queries[j]+static_cast<size_t>(i)*widths[j],r,
                        ds,ix,1,k,widths[j],ks,nk,mu,lin);
            for(int t=0;t<nk;++t) {
                size_t at=(static_cast<size_t>(j)*nk+t)*m+i;
                mean[at]=mu[t];linear[at]=lin[t];
            }
        }
    }
    diag[0]=scans;diag[1]=shared;diag[2]=visits;diag[3]=tree.nodes.size();
    diag[4]=e?total:scans+shared;
}
