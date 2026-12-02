#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
/* One kernel for all four levels, reuse work array.  Arithmetic
   order of reductions can differ from NumPy; no fast-math. */
double score(int n,const int32_t *x,const int32_t *y,const double *r,const double *r2){
    double h[4096],g[4096],s[4096];
    int d=y!=NULL?2:1,B=64,p=d==2?4096:64;
    memset(h,0,p*sizeof(double));memset(g,0,p*sizeof(double));memset(s,0,p*sizeof(double));
    for(int i=0;i<n;i++){
      int j=d==2?64*x[i]+y[i]:x[i];
      h[j]+=r[i];g[j]+=1.;s[j]+=r2[i];
    }
    double best=-INFINITY;
    for(int lev=0;lev<4;lev++){
      double sum=0.;
      for(int j=0;j<p;j++){
        double den=g[j]+1.,hh=h[j]*h[j];
        sum+=2.*(hh-s[j])/den-((g[j]-2.)*hh+s[j])/(den*den);
      }
      if(sum/n>best)best=sum/n;
      if(lev==3)break;
      int m=B/2;
      if(d==1){for(int i=0;i<m;i++){int z=2*i;h[i]=h[z]+h[z+1];g[i]=g[z]+g[z+1];s[i]=s[z]+s[z+1];}}
      else for(int i=0;i<m;i++)for(int j=0;j<m;j++){
        int z=2*i*B+2*j,k=i*m+j;
        h[k]=((h[z]+h[z+1])+h[z+B])+h[z+B+1];
        g[k]=((g[z]+g[z+1])+g[z+B])+g[z+B+1];
        s[k]=((s[z]+s[z+1])+s[z+B])+s[z+B+1];
      }
      B=m;p=d==2?B*B:B;
    }
    return best;
}
void batch(int n,int d,int m,const int32_t *I,const int32_t *pairs,const double *r,const double *r2,double *out){
  for(int j=0;j<m;j++){
    int a=pairs[2*j],b=pairs[2*j+1];
    out[j]=score(n,I+(size_t)a*n,b<0?NULL:I+(size_t)b*n,r,r2);
  }
}
