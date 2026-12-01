/* SPDX-License-Identifier: Apache-2.0
 * Exact classical-vs-Strassen baseline for MM94 research.
 * This is a baseline only; it does not implement polynomial packing or 9/4.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MOD 998244353u
typedef uint32_t u32;
typedef struct { uint64_t muls, adds; } Counts;

static u32 addm(u32 a,u32 b){u32 x=a+b;return x>=MOD?x-MOD:x;}
static u32 subm(u32 a,u32 b){return a>=b?a-b:a+MOD-b;}
static u32 mulm(u32 a,u32 b){return (u32)((uint64_t)a*b%MOD);}
static u32 *alloc_matrix(size_t n){u32*p=(u32*)calloc(n*n,sizeof(u32));if(!p){perror("calloc");exit(2);}return p;}
static void plus_block(u32*d,const u32*a,const u32*b,size_t n,int sign,Counts*c){
 size_t z=n*n;for(size_t i=0;i<z;i++){d[i]=sign?addm(a[i],b[i]):subm(a[i],b[i]);c->adds++;}
}
static void classical(u32*c,const u32*a,const u32*b,size_t n,Counts*ct){
 memset(c,0,n*n*sizeof(u32));
 for(size_t i=0;i<n;i++)for(size_t k=0;k<n;k++){u32 x=a[i*n+k];for(size_t j=0;j<n;j++){c[i*n+j]=addm(c[i*n+j],mulm(x,b[k*n+j]));ct->muls++;ct->adds++;}}
}
static void recurse(u32*c,const u32*a,const u32*b,size_t n,size_t leaf,Counts*ct){
 if(n<=leaf){classical(c,a,b,n,ct);return;}
 size_t h=n/2,z=h*h;
 u32 *A11=alloc_matrix(h),*A12=alloc_matrix(h),*A21=alloc_matrix(h),*A22=alloc_matrix(h);
 u32 *B11=alloc_matrix(h),*B12=alloc_matrix(h),*B21=alloc_matrix(h),*B22=alloc_matrix(h);
 u32 *X=alloc_matrix(h),*Y=alloc_matrix(h),*P[7];for(int q=0;q<7;q++)P[q]=alloc_matrix(h);
 u32 *T11=alloc_matrix(h),*T12=alloc_matrix(h),*T21=alloc_matrix(h),*T22=alloc_matrix(h);
 for(size_t i=0;i<h;i++)for(size_t j=0;j<h;j++){
  A11[i*h+j]=a[i*n+j];A12[i*h+j]=a[i*n+j+h];A21[i*h+j]=a[(i+h)*n+j];A22[i*h+j]=a[(i+h)*n+j+h];
  B11[i*h+j]=b[i*n+j];B12[i*h+j]=b[i*n+j+h];B21[i*h+j]=b[(i+h)*n+j];B22[i*h+j]=b[(i+h)*n+j+h];
 }
 plus_block(X,A11,A22,h,1,ct);plus_block(Y,B11,B22,h,1,ct);recurse(P[0],X,Y,h,leaf,ct);
 plus_block(X,A21,A22,h,1,ct);recurse(P[1],X,B11,h,leaf,ct);
 plus_block(Y,B12,B22,h,0,ct);recurse(P[2],A11,Y,h,leaf,ct);
 plus_block(Y,B21,B11,h,0,ct);recurse(P[3],A22,Y,h,leaf,ct);
 plus_block(X,A11,A12,h,1,ct);recurse(P[4],X,B22,h,leaf,ct);
 plus_block(X,A21,A11,h,0,ct);plus_block(Y,B11,B12,h,1,ct);recurse(P[5],X,Y,h,leaf,ct);
 plus_block(X,A12,A22,h,0,ct);plus_block(Y,B21,B22,h,1,ct);recurse(P[6],X,Y,h,leaf,ct);
 /* C11=P1+P4-P5+P7; C12=P3+P5; C21=P2+P4; C22=P1-P2+P3+P6 */
 for(size_t i=0;i<z;i++){
  T11[i]=addm(subm(addm(P[0][i],P[3][i]),P[4][i]),0);T11[i]=addm(T11[i],P[6][i]);ct->adds+=3;
  T12[i]=addm(P[2][i],P[4][i]);ct->adds++;
  T21[i]=addm(P[1][i],P[3][i]);ct->adds++;
  T22[i]=addm(addm(subm(P[0][i],P[1][i]),P[2][i]),P[5][i]);ct->adds+=3;
 }
 for(size_t i=0;i<h;i++)for(size_t j=0;j<h;j++){
  c[i*n+j]=T11[i*h+j];c[i*n+j+h]=T12[i*h+j];
  c[(i+h)*n+j]=T21[i*h+j];c[(i+h)*n+j+h]=T22[i*h+j];
 }
 free(A11);free(A12);free(A21);free(A22);free(B11);free(B12);free(B21);free(B22);free(X);free(Y);
 for(int q=0;q<7;q++)free(P[q]);free(T11);free(T12);free(T21);free(T22);
}
static size_t next_pow2(size_t n){size_t p=1;while(p<n)p*=2;return p;}
static uint32_t rng=0x12345678u;
static u32 random_mod(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng%MOD;}
static double seconds(void){return (double)clock()/CLOCKS_PER_SEC;}
int main(int argc,char**argv){
 size_t maxn=argc>1?(size_t)strtoul(argv[1],NULL,10):128;
 size_t leaf=argc>2?(size_t)strtoul(argv[2],NULL,10):16;
 if(!maxn||!leaf){fprintf(stderr,"usage: %s [max-size] [strassen-leaf]\n",argv[0]);return 2;}
 puts("n,padded,method,scalar_multiplications,scalar_additions,seconds,verified");
 for(size_t n=8;n<=maxn;n*=2){
  size_t p=next_pow2(n);u32 *a=alloc_matrix(p),*b=alloc_matrix(p),*ref=alloc_matrix(p),*got=alloc_matrix(p);
  for(size_t i=0;i<p*p;i++){a[i]=random_mod();b[i]=random_mod();}
  Counts nc={0,0},sc={0,0};double t0=seconds();classical(ref,a,b,p,&nc);double tn=seconds()-t0;
  t0=seconds();recurse(got,a,b,p,leaf,&sc);double ts=seconds()-t0;
  int ok=memcmp(ref,got,p*p*sizeof(u32))==0;
  printf("%zu,%zu,classical,%llu,%llu,%.6f,yes\n",n,p,(unsigned long long)nc.muls,(unsigned long long)nc.adds,tn);
  printf("%zu,%zu,strassen_leaf_%zu,%llu,%llu,%.6f,%s\n",n,p,leaf,(unsigned long long)sc.muls,(unsigned long long)sc.adds,ts,ok?"yes":"NO");
  free(a);free(b);free(ref);free(got);if(!ok)return 1;if(n>maxn/2)break;
 }
 return 0;
}
