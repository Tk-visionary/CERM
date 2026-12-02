#include <stdint.h>
#include <stddef.h>
/* Fixed-width active entries, not CSR. Rows with region -1
   have no local coordinates. Only same-region Gram blocks
   are allocated. Each active global index occurs once. */
void moments(int64_t n,int p,int s,int R,int q,const int32_t *ix,
 const double *v,const int32_t *region,const double *z,const double *y,
 double *H,double *h,double *B,double *D,double *g){
 for(int64_t i=0;i<n;i++){
    const int32_t *j=ix+i*s;const double *a=v+i*s;double yi=y[i];
    int r=region[i];const double *u=z+i*q;
    for(int k=0;k<s;k++){
        double ak=a[k];if(ak==0.)continue;
        int c=j[k];h[c]+=ak*yi;double *row=H+(size_t)c*p;
        for(int l=0;l<=k;l++)if(a[l]!=0.)row[j[l]]+=ak*a[l];
        if(r>=0){
            double *b=B+((size_t)r*p+c)*q;
            for(int l=0;l<q;l++)b[l]+=ak*u[l];
        }
    }
    if(r>=0){
        double *d=D+(size_t)r*q*q,*f=g+(size_t)r*q;
        for(int k=0;k<q;k++){
            f[k]+=u[k]*yi;
            for(int l=0;l<=k;l++)d[k*q+l]+=u[k]*u[l];
        }
    }
 }
 for(int i=0;i<p;i++)for(int j=0;j<i;j++)H[(size_t)j*p+i]=H[(size_t)i*p+j];
 for(int r=0;r<R;r++)for(int i=0;i<q;i++)for(int j=0;j<i;j++)D[((size_t)r*q+j)*q+i]=D[((size_t)r*q+i)*q+j];
}
void predict(int64_t n,int s,int q,const int32_t *ix,const double *v,
 const int32_t *region,const double *z,const double *c,const double *b,double *out){
 for(int64_t i=0;i<n;i++){
   double sum=0.;const int32_t *j=ix+i*s;const double *a=v+i*s;
   for(int k=0;k<s;k++)sum+=a[k]*c[j[k]];
   int r=region[i];if(r>=0)for(int k=0;k<q;k++)sum+=z[i*q+k]*b[(size_t)r*q+k];
   out[i]=sum;
 }
}
