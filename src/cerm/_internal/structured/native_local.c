#include <math.h>
#include <stddef.h>
/* Fused small local polynomial ridge. Dimension <= 5 for quadratic,
   <= 12 for linear. No external BLAS overhead. */
static void solve(double *H,double *b,int d){
 for(int j=0;j<d;j++){
  double s=H[j*d+j];for(int k=0;k<j;k++)s-=H[j*d+k]*H[j*d+k];
  H[j*d+j]=sqrt(fmax(s,1e-30));
  for(int i=j+1;i<d;i++){
   s=H[i*d+j];for(int k=0;k<j;k++)s-=H[i*d+k]*H[j*d+k];
   H[i*d+j]=s/H[j*d+j];
  }
 }
 for(int i=0;i<d;i++){
  double s=b[i];for(int j=0;j<i;j++)s-=H[i*d+j]*b[j];b[i]=s/H[i*d+i];
 }
 for(int i=d-1;i>=0;i--){
  double s=b[i];for(int j=i+1;j<d;j++)s-=H[j*d+i]*b[j];b[i]=s/H[i*d+i];
 }
}
void local(const double *Z,const double *w,const double *y,int n,int k,int d,double ridge,double *out){
 for(int i=0;i<n;i++){
  const double *z=Z+(size_t)i*k*d,*v=w+(size_t)i*k,*r=y+(size_t)i*k;
  double mu[d],H[d*d],b[d],ym=0;
  for(int j=0;j<d;j++){mu[j]=b[j]=0;for(int l=0;l<d;l++)H[j*d+l]=0;}
  for(int a=0;a<k;a++){ym+=v[a]*r[a];for(int j=0;j<d;j++)mu[j]+=v[a]*z[a*d+j];}
  for(int a=0;a<k;a++){
   double u[d];for(int j=0;j<d;j++)u[j]=z[a*d+j]-mu[j];
   double t=v[a]*(r[a]-ym);
   for(int j=0;j<d;j++){
    b[j]+=u[j]*t;double q=v[a]*u[j];
    for(int l=0;l<=j;l++)H[j*d+l]+=q*u[l];
   }
  }
  for(int j=0;j<d;j++)H[j*d+j]+=ridge;
  solve(H,b,d);double p=ym;for(int j=0;j<d;j++)p-=mu[j]*b[j];out[i]=p;
 }
}

/* All four k settings for one/two-dimensional views in one native
   pass. Exact normalized Gaussian weights and centered ridge moments.
   Neighbor indices come from the unchanged scipy KDTree query. */
#include <stdint.h>
void low_bank(const double *A,const double *B,const double *r,
 const double *dist,const int64_t *ix,int n,int K,int d,
 const int64_t *ks,int nk,double *mean,double *linear) {
 for(int i=0;i<n;i++){
  const double *u=B+(size_t)i*d,*dd=dist+(size_t)i*K;
  const int64_t *ii=ix+(size_t)i*K;
  double x[K],y[K],v[K],ww[K];
  for(int j=0;j<K;j++){
   const double *a=A+(size_t)ii[j]*d;
   x[j]=a[0]-u[0];y[j]=d==2?a[1]-u[1]:0.;v[j]=r[ii[j]];
  }
  for(int z=0;z<nk;z++){
   int k=(int)ks[z];double h=fmax(dd[k-1],1e-8),sum=0.,mx=0.,my=0.,mr=0.;
   for(int j=0;j<k;j++){
    double t=dd[j]/h,w=exp(-2*t*t);
    ww[j]=w;sum+=w;mx+=w*(x[j]/h);my+=w*(y[j]/h);mr+=w*v[j];
   }
   mx/=sum;my/=sum;mr/=sum;
   double xx=.05,xy=0.,yy=.05,xr=0.,yr=0.;
   for(int j=0;j<k;j++){
    double w=ww[j]/sum,p=x[j]/h-mx,q=y[j]/h-my,e=v[j]-mr;
    xx+=w*p*p;xy+=w*p*q;yy+=w*q*q;xr+=w*p*e;yr+=w*q*e;
   }
   double p=mr;
   if(d==1)p-=mx*xr/xx;
   else{
    double l=xy/xx,b=(yr-l*xr)/(yy-l*xy),a=(xr-xy*b)/xx;
    p-=mx*a+my*b;
   }
   mean[(size_t)z*n+i]=mr;linear[(size_t)z*n+i]=p;
  }
 }
}

/* Fixed per-query radial weights, reusable prefix statistics.
   Normalize distances by maximum queried distance; original scale
   of local slope ridge is restored separately at every k.
   Kernel modes: 0 uniform, 1 gaussian at farthest neighbor,
   2 rational with query-specific median-distance scale. */
void prefix_bank(const double *A,const double *B,const double *r,
 const double *dist,const int64_t *ix,int n,int K,int d,
 const int64_t *ks,int nk,int mode,double *mean,double *linear) {
 for(int i=0;i<n;i++){
  const double *u=B+(size_t)i*d,*dd=dist+(size_t)i*K;
  const int64_t *ii=ix+(size_t)i*K;
  double h=fmax(dd[K-1],1e-8),hm=fmax(dd[(K-1)/2],1e-8);
  double m[d],G[d*d],b[d],H[d*d],q[d];
  for(int j=0;j<d;j++){m[j]=b[j]=0;for(int l=0;l<d;l++)G[j*d+l]=0;}
  double s=0,ym=0;int z=0;
  for(int j=0;j<K;j++){
   const double *a=A+(size_t)ii[j]*d;
   double t=dd[j]/h,w=1.;
   if(mode==1)w=exp(-2*t*t);
   else if(mode==2){double t0=dd[j]/hm;w=1./(1.+t0*t0);}
   double v=r[ii[j]],x[d];
   s+=w;ym+=w*v;
   for(int l=0;l<d;l++)x[l]=(a[l]-u[l])/h;
   for(int l=0;l<d;l++){
    m[l]+=w*x[l];b[l]+=w*x[l]*v;
    for(int p=0;p<=l;p++)G[l*d+p]+=w*x[l]*x[p];
   }
   if(z<nk && j+1==ks[z]){
    double mu=ym/s,scale=fmax(dd[j],1e-8)/h;
    for(int l=0;l<d;l++){
     q[l]=b[l]/s-(m[l]/s)*mu;
     for(int p=0;p<=l;p++)H[l*d+p]=G[l*d+p]/s-(m[l]/s)*(m[p]/s);
     H[l*d+l]+=.05*scale*scale;
    }
    solve(H,q,d);double p=mu;
    for(int l=0;l<d;l++)p-=m[l]/s*q[l];
    mean[(size_t)z*n+i]=mu;linear[(size_t)z*n+i]=p;z++;
   }
  }
 }
}
