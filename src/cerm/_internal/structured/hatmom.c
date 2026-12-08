#include <stddef.h>
/* Sparse hat design: exactly two adjacent nonzeros per row.
   C uses [k,s] layout. Caller initializes all outputs to zero. */
void hatmom(const double *A,const double *y,const double *phi,
 const double *x,int n,int s,int k,double *C,double *diag,double *off,
 double *rhs,double *mu,double *sumz,double *cp,double *out) {
 for(int i=0;i<n;i++) {
  double t=x[i]*(k-1);if(t<0)t=0;if(t>k-1)t=k-1;
  int j=(int)t;if(j>=k-1)j=k-2;
  double u=t-j,p=phi[i],w0=p*(1-u),w1=p*u;
  diag[j]+=w0*w0;diag[j+1]+=w1*w1;off[j]+=w0*w1;
  rhs[j]+=w0*y[i];rhs[j+1]+=w1*y[i];
  mu[j]+=p*w0;mu[j+1]+=p*w1;sumz[j]+=w0;sumz[j+1]+=w1;
  out[0]+=p*p;out[1]+=p*y[i];out[2]+=p;
  const double *a=A+(size_t)i*s;
  double *c0=C+(size_t)j*s,*c1=c0+s;
  for(int l=0;l<s;l++){
   c0[l]+=a[l]*w0;c1[l]+=a[l]*w1;cp[l]+=a[l]*p;
  }
 }
}
