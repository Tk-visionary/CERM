#include <stdint.h>
#include <stddef.h>
/* Each row follows one path, rather than scanning the whole
   label array at every split. Stable counting scatter. */
void route(int64_t n,int d,const double *x,const int32_t *axis,
 const int32_t *cut,const int32_t *left,const int32_t *right,
 const int32_t *leaf,int32_t *out){
 for(int64_t i=0;i<n;i++){
   int j=0;
   while(axis[j]>=0)j=x[i*d+axis[j]]*16.<cut[j]?left[j]:right[j];
   out[i]=leaf[j];
 }
}
void groups(int64_t n,int R,const int32_t *ids,int64_t *ptr,int64_t *order){
 for(int64_t i=0;i<n;i++)if(ids[i]>=0)ptr[ids[i]+1]++;
 for(int j=0;j<R;j++)ptr[j+1]+=ptr[j];
 /* ptr entries used as next write cursor, then restored. */
 for(int64_t i=0;i<n;i++)if(ids[i]>=0)order[ptr[ids[i]]++]=i;
 for(int j=R;j>0;j--)ptr[j]=ptr[j-1];ptr[0]=0;
}
