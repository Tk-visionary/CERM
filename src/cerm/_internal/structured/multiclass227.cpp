#include <cmath>
#include <algorithm>
extern "C" {
// In-place exact class Hessian action (up to floating point rounding).
void hvp_rows(double* q,const double* p,int n,int k) {
 for(int i=0;i<n;i++){
  double s=0; for(int c=0;c<k;c++) s+=p[i*k+c]*q[i*k+c];
  for(int c=0;c<k;c++) q[i*k+c]=p[i*k+c]*(q[i*k+c]-s);
 }
}
// Fused exact softmax, loss and residual, with sum-zero logits gradient.
double softmax_rows(const double* f,const double* y,double* p,double* r,int n,int k){
 double loss=0;
 for(int i=0;i<n;i++){
  const double* a=f+i*k; const double* b=y+i*k;
  double* u=p+i*k; double* v=r+i*k;
  double mx=*std::max_element(a,a+k), s=0, yf=0;
  for(int c=0;c<k;c++){u[c]=std::exp(a[c]-mx);s+=u[c];yf+=b[c]*(a[c]-mx);}
  loss+=std::log(s)-yf;
  for(int c=0;c<k;c++){u[c]/=s;v[c]=u[c]-b[c];}
 }
 return loss;
}
}
extern "C" void hvp_rows_f(float* q,const float* p,int n,int k) {
 for(int i=0;i<n;i++){
  float s=0;for(int c=0;c<k;c++)s+=p[i*k+c]*q[i*k+c];
  for(int c=0;c<k;c++)q[i*k+c]=p[i*k+c]*(q[i*k+c]-s);
 }
}
#include <algorithm>
#include <cmath>
#include <vector>
struct Pair{double d;int j;};
static inline bool lt(const Pair&a,const Pair&b){return a.d<b.d||(a.d==b.d&&a.j<b.j);}
extern "C" void multi_post(const float* D,const int* y,double* out,int n,int m,int k){
 const int q=std::min(m,32);std::vector<double> cnt(k),minc(k);
 Pair v[32];
 for(int i=0;i<n;i++){
  const float* d=D+i*m;
  std::fill(minc.begin(),minc.end(),1e100);
  for(int j=0;j<q;j++){v[j]={d[j],j};minc[y[j]]=std::min(minc[y[j]],double(d[j]));}
  std::make_heap(v,v+q,lt);
  for(int j=q;j<m;j++){
   Pair p={d[j],j};minc[y[j]]=std::min(minc[y[j]],p.d);
   if(lt(p,v[0])){std::pop_heap(v,v+q,lt);v[q-1]=p;std::push_heap(v,v+q,lt);}
  }
  std::sort(v,v+q,lt);
  const int scales[3]={4,8,32};
  for(int s=0;s<3;s++){
   int l=std::min(q,scales[s]);double bw=std::max(v[l-1].d,1e-12),sum=0.;
   std::fill(cnt.begin(),cnt.end(),0.);
   for(int j=0;j<l;j++){double w=std::exp(-2.*(v[j].d-v[0].d)/bw);cnt[y[v[j].j]]+=w;sum+=w;}
   for(int c=0;c<k;c++)out[(i*4+s)*k+c]=(cnt[c]+.005)/(sum+.005*k);
  }
  // Relative class-nearest distance, scale based on local neighbor radius.
  double bw=std::max(v[std::min(q,8)-1].d,1e-12),sum=0.;
  for(int c=0;c<k;c++){cnt[c]=std::exp(-4.*(minc[c]-v[0].d)/bw);sum+=cnt[c];}
  for(int c=0;c<k;c++)out[(i*4+3)*k+c]=(cnt[c]+.001)/(sum+.001*k);
 }
}
