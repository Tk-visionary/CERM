#include <stdint.h>
#include <stddef.h>
/* Cross moments for one leaf, using already packed global
   entries. No full Gram reassembly or row-wise CSR. */
void cross(int64_t n,int s,int q,const int64_t *rows,
 const int32_t *ix,const double *v,const double *z,double *B){
 for(int64_t a=0;a<n;a++){
   int64_t i=rows[a];const int32_t *j=ix+i*s;
   const double *w=v+i*s,*u=z+a*q;
   for(int k=0;k<s;k++){
      double t=w[k];if(t==0.)continue;
      double *b=B+(size_t)j[k]*q;
      for(int l=0;l<q;l++)b[l]+=t*u[l];
   }
 }
}
