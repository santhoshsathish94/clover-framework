/* Matrix-valued primal polynomial packing experiment.
 * Each coefficient operation is a genuine MxK by KxN matrix multiplication
 * over F_998244353. This verifies the shared-left primal layer at matrix
 * level; it is not the complete arbitrary-matrix MM exponent construction.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define MOD 998244353u
typedef uint32_t u32; typedef uint64_t u64;
static u32 rng=0x6a09e667u;
static u32 rnd(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng%MOD;}
static u32 add(u32 a,u32 b){u32 x=a+b;return x>=MOD?x-MOD:x;}
static u32 sub(u32 a,u32 b){return a>=b?a-b:a+MOD-b;}
static u32 mul(u32 a,u32 b){return (u32)((u64)a*b%MOD);}
typedef struct {size_t rows,cols;u32*v;} Mat;
static Mat mat_new(size_t r,size_t c){Mat x={r,c,calloc(r*c,sizeof(u32))};if(!x.v){fprintf(stderr,"allocation failed\n");exit(2);}return x;}
static void mat_free(Mat*x){free(x->v);x->v=NULL;}
static void mat_add_inplace(Mat*d,const Mat*s,int sign){if(!d->v||!s->v){fprintf(stderr,"invalid matrix coefficient\n");exit(3);}size_t n=d->rows*d->cols;for(size_t i=0;i<n;i++)d->v[i]=sign?add(d->v[i],s->v[i]):sub(d->v[i],s->v[i]);}
static void mat_mul_add(Mat*out,const Mat*A,const Mat*B){if(A->cols!=B->rows||out->rows!=A->rows||out->cols!=B->cols){fprintf(stderr,"matrix dimension mismatch\n");exit(2);}for(size_t i=0;i<A->rows;i++)for(size_t k=0;k<A->cols;k++){u32 x=A->v[i*A->cols+k];for(size_t j=0;j<B->cols;j++){size_t z=i*out->cols+j;out->v[z]=add(out->v[z],mul(x,B->v[k*B->cols+j]));}}}
static int mat_eq(const Mat*a,const Mat*b){return a->rows==b->rows&&a->cols==b->cols&&!memcmp(a->v,b->v,a->rows*a->cols*sizeof(u32));}
typedef struct {size_t len,rows,cols;Mat*c;} MPoly;
static MPoly poly_new(size_t n,size_t r,size_t c){MPoly p={n,r,c,calloc(n,sizeof(Mat))};if(!p.c)exit(2);for(size_t i=0;i<n;i++)p.c[i]=mat_new(r,c);return p;}
static void poly_free(MPoly*p){for(size_t i=0;i<p->len;i++)mat_free(&p->c[i]);free(p->c);}
static void poly_mul(const MPoly*A,const MPoly*B,MPoly*O){if(A->cols!=B->rows||O->len!=A->len+B->len-1)exit(2);for(size_t i=0;i<A->len;i++)for(size_t j=0;j<B->len;j++)mat_mul_add(&O->c[i+j],&A->c[i],&B->c[j]);}
static void poly_shift_add(MPoly*D,const MPoly*S,size_t off,int sign){for(size_t i=0;i<S->len&&i+off<D->len;i++)mat_add_inplace(&D->c[i+off],&S->c[i],sign);}
static int run_shape(size_t m,size_t k,size_t n,size_t a,size_t b,size_t t,size_t c){
 size_t s=a+b-1,sl=b+t,wl=a+sl-1,total=c*t+wl;
 if(c*t<a+2*b-1){fprintf(stderr,"invalid packing parameters\n");return 1;}
 MPoly A=poly_new(a,m,k),Q=poly_new(s,k,n),Qpad=poly_new(c*t,k,n);
 MPoly*P=calloc(c+1,sizeof(MPoly)),*want=calloc(c+1,sizeof(MPoly)),*W=calloc(c,sizeof(MPoly));if(!P||!want||!W)exit(2);
 for(size_t i=0;i<a;i++)for(size_t z=0;z<m*k;z++)A.c[i].v[z]=rnd();
 for(size_t i=0;i<s;i++)for(size_t z=0;z<k*n;z++){Q.c[i].v[z]=rnd();Qpad.c[i].v[z]=Q.c[i].v[z];}
 for(size_t j=0;j<=c;j++){P[j]=poly_new(b,k,n);want[j]=poly_new(s,m,n);for(size_t i=0;i<b;i++)for(size_t z=0;z<k*n;z++)P[j].c[i].v[z]=rnd();poly_mul(&A,&P[j],&want[j]);}
 for(size_t j=0;j<c;j++){
  MPoly E=poly_new(sl,k,n),Wj=poly_new(wl,m,n),Qb=poly_new(t,k,n),eps=poly_new(a+t-1,m,n);
  for(size_t i=0;i<b;i++)mat_add_inplace(&E.c[i],&P[j].c[i],1);
  for(size_t i=0;i<b;i++)mat_add_inplace(&E.c[i+t],&P[j+1].c[i],0);
  poly_mul(&A,&E,&Wj);
  for(size_t i=0;i<t;i++)mat_add_inplace(&Qb.c[i],&Qpad.c[j*t+i],1);
  poly_mul(&A,&Qb,&eps);
  W[j]=poly_new(wl+a+t-1,m,n);
  for(size_t i=0;i<wl;i++)mat_add_inplace(&W[j].c[i],&Wj.c[i],1);
  for(size_t i=0;i<a+t-1;i++)mat_add_inplace(&W[j].c[wl+i],&eps.c[i],1);
  poly_free(&E);poly_free(&Wj);poly_free(&Qb);poly_free(&eps);
 }
 MPoly W0=poly_new(total,m,n),W1=poly_new(total,m,n);
 for(size_t j=0;j<c;j++){MPoly low={wl,m,n,W[j].c},eps={a+t-1,m,n,W[j].c+wl};poly_shift_add(&W0,&low,t*j,1);poly_shift_add(&W1,&eps,t*j+b,1);}
 int ok=1;MPoly rec=poly_new(s,m,n);
 for(size_t i=0;i<s;i++)for(size_t z=0;z<m*n;z++)rec.c[i].v[z]=W0.c[i].v[z];
 for(size_t i=0;i<s;i++)if(!mat_eq(&rec.c[i],&want[0].c[i]))ok=0;
 for(size_t j=0;j<c;j++){MPoly next=poly_new(s,m,n);for(size_t x=0;x<s;x++)for(size_t z=0;z<m*n;z++){size_t pos=x+t;u32 lhs=pos<s?rec.c[pos].v[z]:0,rhs=pos<wl?W[j].c[pos].v[z]:0;next.c[x].v[z]=sub(lhs,rhs);}poly_free(&rec);rec=next;for(size_t x=0;x<s;x++)if(!mat_eq(&rec.c[x],&want[j+1].c[x]))ok=0;}
 MPoly AQ=poly_new(a+s-1,m,n),mid=poly_new(b,m,n);poly_mul(&A,&Q,&AQ);
 for(size_t x=0;x<b;x++)for(size_t z=0;z<m*n;z++)mid.c[x].v[z]=W1.c[s+x].v[z];
 for(size_t x=0;x<b;x++)if(!mat_eq(&mid.c[x],&AQ.c[a-1+x]))ok=0;
 printf("matrix packing M=%zuxK=%zuxN=%zu | a=%zu b=%zu c=%zu t=%zu | %zu packed dual-lane source products -> %zu full targets + middle | %s\n",m,k,n,a,b,c,t,c,c+2,ok?"PASS":"FAIL");
 poly_free(&A);poly_free(&Q);poly_free(&Qpad);poly_free(&W0);poly_free(&W1);poly_free(&rec);poly_free(&AQ);poly_free(&mid);
 for(size_t j=0;j<=c;j++){poly_free(&P[j]);poly_free(&want[j]);}for(size_t j=0;j<c;j++)poly_free(&W[j]);
 free(P);free(want);free(W);return ok?0:1;
}
int main(void){int errors=0;for(size_t cycle=1;cycle<=10;cycle++){printf("MATRIX CYCLE %zu/10\n",cycle);errors|=run_shape(2+cycle,3+(cycle%5),2+(cycle%4),2,2,3,3);errors|=run_shape(8+cycle,7+(cycle%4),6+(cycle%3),3,2,4,3);errors|=run_shape(16+cycle,12+(cycle%5),10+(cycle%4),2,3,4,3);errors|=run_shape(5+(cycle%3),3+(cycle%4),4+(cycle%5),3,3,4,4);if(errors){fprintf(stderr,"matrix packing failed in cycle %zu\n",cycle);return 1;}}puts("10/10 matrix-level cycles PASS");return 0;}
