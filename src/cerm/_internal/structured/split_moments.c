#include <stddef.h>
/* Accumulate disjoint quantile-bin moments, then prefix them.
 * Each row has one bin per split axis, so avoid multiplying by all masks. */
void splitmom(const double *R,const double *E,const double *Q,const double *cuts,
 const int *off,int n,int d,int q,double *L,double *V){
 for(int j=0;j<d;j++){
  int a=off[j],b=off[j+1];if(a==b)continue;
  for(int i=0;i<n;i++){
   double x=R[(size_t)i*d+j];int t=a;
   while(t<b && x>cuts[t])t++;
   if(t==b)continue;
   const double *e=E+(size_t)i*q,*v=Q+(size_t)i*q;
   double *l=L+(size_t)t*q,*w=V+(size_t)t*q;
   for(int k=0;k<q;k++){l[k]+=e[k];w[k]+=v[k];}
  }
  for(int t=a+1;t<b;t++){
   double *l=L+(size_t)t*q,*v=V+(size_t)t*q;
   for(int k=0;k<q;k++){l[k]+=l[k-q];v[k]+=v[k-q];}
  }
 }
}
