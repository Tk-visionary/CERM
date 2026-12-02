#include <stddef.h>
#include <stdint.h>
/* H[split_axis,bin,2+3*d].  count, residual sum, feature
   sum, squared feature sum, residual-feature product. */
void hist(int n,int d,int B,int m,const int32_t *ids,const uint8_t *bins,const double *z,const double *r,double *H){
 int stride=2+3*d;
 for(int a=0;a<m;a++){
  int i=ids[a];const double *v=z+(size_t)i*d;double e=r[i];
  for(int j=0;j<d;j++){
   double *h=H+((size_t)j*B+bins[(size_t)i*d+j])*stride;
   h[0]+=1.;h[1]+=e;
   for(int k=0;k<d;k++){double x=v[k];h[2+k]+=x;h[2+d+k]+=x*x;h[2+2*d+k]+=x*e;}
  }
 }
}
