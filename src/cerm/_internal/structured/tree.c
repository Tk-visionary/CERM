/* Stable presorted conditional-residual tree. No fast-math/FMA. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct {
    const double *x, *r;
    int n,d,depth,minleaf,cap;
    int32_t *order,*tmp,*axis;
    double *cut;
    uint8_t *mark;
} Context;
static void grow(Context *c,int node,int lo,int hi,int level) {
    int n=hi-lo,d=c->d,N=c->n;
    c->axis[node]=-1;
    if(level==c->depth || n<2*c->minleaf) return;
    int kmin=n/3>c->minleaf?n/3:c->minleaf;
    int kmax=2*n/3<n-c->minleaf?2*n/3:n-c->minleaf;
    int axis=-1,kbest=0; double best=-1.,threshold=0.;
    for(int j=0;j<d;j++) {
        int32_t *o=c->order+(size_t)j*N+lo;
        double total=0.,prefix=0.;
        for(int k=0;k<n;k++) total+=c->r[o[k]];
        double score=-1.,t=0.;int kj=0;
        for(int k=1;k<=kmax;k++) {
            prefix+=c->r[o[k-1]];
            if(k<kmin) continue;
            double a=c->x[(size_t)o[k-1]*d+j],b=c->x[(size_t)o[k]*d+j];
            if(!(a<b))continue;
            double z=prefix-(double)k*total/n;
            double g=z*z*n/((double)k*(n-k));
            if(g>score){score=g;kj=k;t=a+(b-a)*.5;}
        }
        if(kj && (score>best || (score==best && j>axis))){
            axis=j;kbest=kj;best=score;threshold=t;
        }
    }
    if(axis<0)return;
    int left=2*node+1,right=left+1;
    if(right>=c->cap)return;
    c->axis[node]=axis;c->cut[node]=threshold;
    int32_t *o=c->order+(size_t)axis*N+lo;
    /* Use threshold comparison rather than kbest to preserve floating ties. */
    int mid=lo;
    for(int k=0;k<n;k++){uint8_t b=c->x[(size_t)o[k]*d+axis]<=threshold;c->mark[o[k]]=b;mid+=b;}
    if(mid==lo||mid==hi){c->axis[node]=-1;return;}
    for(int j=0;j<d;j++){
        int32_t *p=c->order+(size_t)j*N;int a=lo,b=mid;
        for(int k=lo;k<hi;k++){int32_t row=p[k];c->tmp[c->mark[row]?a++:b++]=row;}
        memcpy(p+lo,c->tmp+lo,(size_t)n*sizeof(int32_t));
    }
    grow(c,left,lo,mid,level+1);
    grow(c,right,mid,hi,level+1);
}
int build_tree(const double*x,const double*r,int n,int d,int depth,int minleaf,int cap,int32_t*order,int32_t*axis,double*cut) {
    int32_t *tmp=malloc((size_t)n*sizeof(int32_t));uint8_t *mark=malloc((size_t)n);
    if(!tmp||!mark){free(tmp);free(mark);return 1;}
    Context c={x,r,n,d,depth,minleaf,cap,order,tmp,axis,cut,mark};
    grow(&c,0,0,n,0);free(tmp);free(mark);return 0;
}
