#include <stdint.h>
#include <stddef.h>
/* One pass over routed training rows for local means, followed
   by one pass per dataset for the active local basis values. */
void means(int64_t n,int d,int q,int R,const int32_t *ids,
 const int32_t *axes,const double *X,double *mu,int64_t *cnt){
 for(int64_t i=0;i<n;i++){
    int r=ids[i];if(r<0)continue;cnt[r]++;
    for(int j=1;j<q;j++){
        int a=axes[r*q+j];if(a>=0)mu[r*q+j]+=2.*X[i*d+a]-1.;
    }
 }
 for(int r=0;r<R;r++)if(cnt[r])for(int j=1;j<q;j++)mu[r*q+j]/=cnt[r];
}
void basis(int64_t n,int d,int q,const int32_t *ids,
 const int32_t *axes,const double *X,const double *mu,double *z){
 for(int64_t i=0;i<n;i++){
   int r=ids[i];if(r<0)continue;z[i*q]=1.;
   for(int j=1;j<q;j++){
     int a=axes[r*q+j];if(a>=0)z[i*q+j]=2.*X[i*d+a]-1.-mu[r*q+j];
   }
 }
}
