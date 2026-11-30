/*
 * mm94_lab.c — exact finite-field kernel laboratory for the 9/4 research line.
 *
 * This is NOT a 9/4 matrix multiplication algorithm. It implements and tests
 * low-level polynomial kernels needed by polynomial-packing experiments:
 * schoolbook multiplication, NTT multiplication, coefficient windows, and a
 * modular matrix-multiplication reference.
 *
 * Build: cc -O3 -march=native -std=c11 -Wall -Wextra -pedantic mm94_lab.c -o mm94_lab
 * Run:   ./mm94_lab [matrix_size] [polynomial_length]
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>

#define MOD 998244353u
#define ROOT 3u
#define MAX_NTT (1u << 23)
typedef uint32_t u32;
typedef uint64_t u64;

static inline u32 addm(u32 a,u32 b){u32 x=a+b;return x>=MOD?x-MOD:x;}
static inline u32 subm(u32 a,u32 b){return a>=b?a-b:a+MOD-b;}
static inline u32 mulm(u32 a,u32 b){return (u32)(((u64)a*b)%MOD);}
static u32 powm(u32 a,u32 e){u32 r=1;while(e){if(e&1)r=mulm(r,a);a=mulm(a,a);e>>=1;}return r;}
static double now_sec(void){struct timespec ts;timespec_get(&ts,TIME_UTC);return (double)ts.tv_sec+(double)ts.tv_nsec*1e-9;}
static u32 *alloc_u32(size_t n){u32*p=(u32*)calloc(n,sizeof(u32));if(!p){fprintf(stderr,"allocation failed (%zu elements)\\n",n);exit(2);}return p;}
static u32 rng_state=0x9e3779b9u;
static u32 rnd(void){rng_state^=rng_state<<13;rng_state^=rng_state>>17;rng_state^=rng_state<<5;return rng_state%MOD;}
static void poly_mul_schoolbook(const u32*a,size_t na,const u32*b,size_t nb,u32*out){memset(out,0,(na+nb-1)*sizeof(u32));for(size_t i=0;i<na;i++)for(size_t j=0;j<nb;j++)out[i+j]=addm(out[i+j],mulm(a[i],b[j]));}
static void ntt(u32*a,size_t n,int invert){for(size_t i=1,j=0;i<n;i++){size_t bit=n>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j){u32 t=a[i];a[i]=a[j];a[j]=t;}}for(size_t len=2;len<=n;len<<=1){u32 wl=powm(ROOT,(MOD-1)/(u32)len);if(invert)wl=powm(wl,MOD-2);for(size_t i=0;i<n;i+=len){u32 w=1;for(size_t j=0;j<len/2;j++){u32 u=a[i+j],v=mulm(a[i+j+len/2],w);a[i+j]=addm(u,v);a[i+j+len/2]=subm(u,v);w=mulm(w,wl);}}}if(invert){u32 invn=powm((u32)n,MOD-2);for(size_t i=0;i<n;i++)a[i]=mulm(a[i],invn);}}
static int poly_mul_ntt(const u32*a,size_t na,const u32*b,size_t nb,u32*out){size_t need=na+nb-1,n=1;while(n<need)n<<=1;if(n>MAX_NTT)return 0;u32*x=alloc_u32(n),*y=alloc_u32(n);memcpy(x,a,na*sizeof(u32));memcpy(y,b,nb*sizeof(u32));ntt(x,n,0);ntt(y,n,0);for(size_t i=0;i<n;i++)x[i]=mulm(x[i],y[i]);ntt(x,n,1);memcpy(out,x,need*sizeof(u32));free(x);free(y);return 1;}
static void poly_window(const u32*s,size_t n,long first,size_t count,u32*d){for(size_t i=0;i<count;i++){long k=first+(long)i;d[i]=(k>=0&&(size_t)k<n)?s[k]:0;}}
static void matmul_ref(const u32*A,const u32*B,u32*C,size_t n){memset(C,0,n*n*sizeof(u32));for(size_t i=0;i<n;i++)for(size_t k=0;k<n;k++){u32 v=A[i*n+k];for(size_t j=0;j<n;j++)C[i*n+j]=addm(C[i*n+j],mulm(v,B[k*n+j]));}}
static int test_poly(size_t n){u32*a=alloc_u32(n),*b=alloc_u32(n),*p=alloc_u32(2*n-1),*q=alloc_u32(2*n-1);for(size_t i=0;i<n;i++){a[i]=rnd();b[i]=rnd();}double t0=now_sec();poly_mul_schoolbook(a,n,b,n,p);double t1=now_sec();int have=poly_mul_ntt(a,n,b,n,q);double t2=now_sec();int ok=have&&memcmp(p,q,(2*n-1)*sizeof(u32))==0;size_t probes[5]={0,n/3,n-1,n,2*n-2};for(size_t z=0;z<5;z++){size_t k=probes[z];u32 s=0;size_t lo=k>=n?k-(n-1):0,hi=k<n?k:n-1;for(size_t i=lo;i<=hi;i++)s=addm(s,mulm(a[i],b[k-i]));if(s!=q[k])ok=0;}u32*mid=alloc_u32(n);poly_window(q,2*n-1,(long)n/2,n,mid);int win=memcmp(mid,q+n/2,n*sizeof(u32))==0;printf("polynomial: %zu x %zu | schoolbook %.6fs | NTT %.6fs | full compare %s | 5 coefficient probes %s | middle window %s\\n",n,n,t1-t0,t2-t1,ok?"PASS":"FAIL",ok?"PASS":"FAIL",win?"PASS":"FAIL");free(a);free(b);free(p);free(q);free(mid);return(ok&&win)?0:1;}
static int test_matrix(size_t n){if(n>2048){fprintf(stderr,"matrix too large (max 2048)\\n");return 2;}size_t nn=n*n;u32*A=alloc_u32(nn),*B=alloc_u32(nn),*C=alloc_u32(nn),*D=alloc_u32(nn),*BT=alloc_u32(nn);for(size_t i=0;i<nn;i++){A[i]=rnd();B[i]=rnd();}double t0=now_sec();matmul_ref(A,B,C,n);double t1=now_sec();for(size_t i=0;i<n;i++)for(size_t j=0;j<n;j++)BT[j*n+i]=B[i*n+j];double t2=now_sec();for(size_t i=0;i<n;i++)for(size_t j=0;j<n;j++){u32 s=0;for(size_t k=0;k<n;k++)s=addm(s,mulm(A[i*n+k],BT[j*n+k]));D[i*n+j]=s;}double t3=now_sec();int ok=memcmp(C,D,nn*sizeof(u32))==0;printf("matrix: %zux%zu | reference %.6fs | independent loop-order %.6fs | %s\\n",n,n,t1-t0,t3-t2,ok?"PASS":"FAIL");free(A);free(B);free(C);free(D);free(BT);return ok?0:1;}
int main(int argc,char**argv){size_t n=64,p=256;if(argc>1)n=(size_t)strtoull(argv[1],NULL,10);if(argc>2)p=(size_t)strtoull(argv[2],NULL,10);if(!n||!p){fprintf(stderr,"sizes must be positive\\n");return 2;}printf("MM94 kernel lab | F_%u | NTT root %u | max NTT %u\\n",MOD,ROOT,MAX_NTT);printf("Scope: polynomial kernels only; no packing identity or 9/4 matrix algorithm claimed.\\n");int a=test_poly(p),b=test_matrix(n);return(a||b)?1:0;}
