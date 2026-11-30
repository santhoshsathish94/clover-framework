/* Exact finite-field test of the primal (c+2)-for-c polynomial packing.
 * This is a faithful finite instance of Theorem 3.1's telescoping gadget,
 * not the complete 9/4 matrix-multiplication construction.
 * Build: cc -O2 -std=c11 -Wall -Wextra -pedantic mm94_primal.c -o mm94_primal
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define P 998244353u
typedef uint32_t u32; typedef uint64_t u64;
static u32 add(u32 a,u32 b){u32 x=a+b;return x>=P?x-P:x;}
static u32 sub(u32 a,u32 b){return a>=b?a-b:a+P-b;}
static u32 mul(u32 a,u32 b){return (u32)((u64)a*b%P);}
static u32 st=0x243f6a88u;
static u32 rnd(void){st^=st<<13;st^=st>>17;st^=st<<5;return st%P;}
static void conv(const u32*a,size_t na,const u32*b,size_t nb,u32*out){memset(out,0,(na+nb-1)*sizeof(*out));for(size_t i=0;i<na;i++)for(size_t j=0;j<nb;j++)out[i+j]=add(out[i+j],mul(a[i],b[j]));}
static void shifted_add(u32*d,size_t nd,const u32*s,size_t ns,size_t off,u32 sign){for(size_t i=0;i<ns&&i+off<nd;i++)d[i+off]=sign?add(d[i+off],s[i]):sub(d[i+off],s[i]);}
static int run_case(size_t a,size_t b,size_t c,size_t t){
 const size_t s=a+b-1, src_len=b+t, wlen=a+src_len-1, total= c*t+wlen;
 if(c*t<a+2*b-1){printf("invalid case: ct must be >= a+2b-1\n");return 1;}
 u32*A=calloc(a,sizeof(u32)),*Q=calloc(s,sizeof(u32));
 u32**Ps=calloc(c+1,sizeof(u32*)),**Ws=calloc(c,sizeof(u32*)),**want=calloc(c+1,sizeof(u32*));
 for(size_t i=0;i<a;i++)A[i]=rnd();
 for(size_t i=0;i<s;i++)Q[i]=rnd();
 for(size_t j=0;j<=c;j++){Ps[j]=calloc(b,sizeof(u32));want[j]=calloc(a+b-1,sizeof(u32));for(size_t k=0;k<b;k++)Ps[j][k]=rnd();conv(A,a,Ps[j],b,want[j]);}
 u32*Qblocks=calloc(c*t,sizeof(u32));
 memcpy(Qblocks,Q,s*sizeof(u32));
 for(size_t j=0;j<c;j++){
   u32*E0=calloc(src_len,sizeof(u32)),*w0=calloc(wlen,sizeof(u32)),*w1=calloc(a+t-1,sizeof(u32));
   for(size_t k=0;k<b;k++)E0[k]=Ps[j][k];
   for(size_t k=0;k<b;k++)E0[k+t]=sub(E0[k+t],Ps[j+1][k]);
   conv(A,a,E0,src_len,w0);
   /* Separate epsilon lane: A * z^b Q^(j). */
   u32*qb=calloc(t,sizeof(u32));memcpy(qb,Qblocks+j*t,t*sizeof(u32));conv(A,a,qb,t,w1);
   Ws[j]=calloc(wlen+(a+t-1),sizeof(u32));memcpy(Ws[j],w0,wlen*sizeof(u32));memcpy(Ws[j]+wlen,w1,(a+t-1)*sizeof(u32));
   free(E0);free(w0);free(w1);free(qb);
 }
 /* Decode the telescoping sum W = sum z^(t*j) W_j in two epsilon lanes. */
 u32*W0=calloc(total,sizeof(u32)),*W1=calloc(total,sizeof(u32));
 for(size_t j=0;j<c;j++){shifted_add(W0,total,Ws[j],wlen,t*j,1);shifted_add(W1,total,Ws[j]+wlen,a+t-1,t*j+b,1);}
 /* Full products: recover AP1 from W0's first s coefficients, then AP(j+1)
    from APj - Wj = z^t AP(j+1). */
 int ok=1;u32*recovered=calloc(a+b-1,sizeof(u32));
 memcpy(recovered,W0,s*sizeof(u32));
 if(memcmp(recovered,want[0],s*sizeof(u32)))ok=0;
 for(size_t j=0;j<c;j++){
   u32*wj=Ws[j];
   u32*next=calloc(a+b-1,sizeof(u32));
   /* Wj[k+t] = APj[k+t] - AP(j+1)[k]. */
   for(size_t k=0;k<a+b-1;k++){
     size_t pos=k+t;
     u32 lhs=pos<a+b-1?recovered[pos]:0;
     u32 rhs=pos<wlen?wj[pos]:0;
     next[k]=sub(lhs,rhs);
   }
   memcpy(recovered,next,(a+b-1)*sizeof(u32));free(next);
   if(memcmp(recovered,want[j+1],(a+b-1)*sizeof(u32)))ok=0;
 }
 /* Middle product: epsilon lane in W at s..s+b-1, shifted back. */
 u32*mid=calloc(b,sizeof(u32)),*midwant=calloc(b,sizeof(u32));
 for(size_t k=0;k<b;k++)mid[k]=W1[s+k];
 /* Q is represented in powers z^(1-s)..z^0; tildeQ has coefficients Q[0..s-1]. */
 u32*aq=calloc(a+s-1,sizeof(u32));conv(A,a,Q,s,aq);
 for(size_t k=0;k<b;k++)midwant[k]=aq[a-1+k];
 if(memcmp(mid,midwant,b*sizeof(u32)))ok=0;
 printf("primal packing a=%zu b=%zu c=%zu t=%zu | sources=%zu targets=%zu | full recovery %s | middle recovery %s | %s\n",a,b,c,t,c,c+2,ok?"PASS":"FAIL",ok?"PASS":"FAIL",ok?"PASS":"FAIL");
 free(A);free(Q);free(Qblocks);free(W0);free(W1);free(recovered);free(mid);free(midwant);free(aq);
 for(size_t j=0;j<=c;j++){free(Ps[j]);free(want[j]);}for(size_t j=0;j<c;j++)free(Ws[j]);
 free(Ps);free(Ws);free(want);return ok?0:1;
}
int main(void){int e=0;for(size_t a=1;a<=8;a++)for(size_t b=1;b<=8;b++)for(size_t t=1;t<=4;t++){size_t c=(a+2*b-1+t-1)/t;if(c<1)c=1;e|=run_case(a,b,c,t);}return e;}
