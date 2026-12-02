#include <stdint.h>
#include <stddef.h>
/* Single-thread CSR row accumulation into a bounded dense normal block.
   The caller canonicalizes each CSR row, including duplicate summation. */
void gram(int64_t n,int32_t p,const int64_t *ptr,const int32_t *ix,const double *v,double *out){
 for(int64_t r=0;r<n;r++){
  for(int64_t a=ptr[r];a<ptr[r+1];a++){
   double va=v[a];double *row=out+(size_t)ix[a]*p;
   for(int64_t b=ptr[r];b<=a;b++) row[ix[b]]+=va*v[b];
  }
 }
 for(int32_t a=0;a<p;a++) for(int32_t b=0;b<a;b++) out[(size_t)b*p+a]=out[(size_t)a*p+b];
}
void cross(int64_t n,int32_t q,const int64_t *ap,const int32_t *ai,const double *av,const int64_t *bp,const int32_t *bi,const double *bv,double *out){
 for(int64_t r=0;r<n;r++){
  for(int64_t a=ap[r];a<ap[r+1];a++){
   double va=av[a];double *row=out+(size_t)ai[a]*q;
   for(int64_t b=bp[r];b<bp[r+1];b++)row[bi[b]]+=va*bv[b];
  }
 }
}
