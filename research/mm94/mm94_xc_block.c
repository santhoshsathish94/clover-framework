/*
 * mm94_xc_block.c — large exact polynomial-block convolution through x-cruncher.
 *
 * Encode each F_p coefficient in a 128-bit radix slot (two uint64_t limbs).
 * For a block of n coefficients, every unreduced convolution coefficient is
 * <= n*(p-1)^2. If that is < 2^128, x-cruncher's exact integer product has
 * no inter-slot carries, so each coefficient is decoded from two limbs.
 *
 * This is a block primitive, not a full 100M-coefficient matrix multiply.
 */
#include "xcruncher.h"
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__SIZEOF_INT128__)
#error "This harness requires compiler support for unsigned __int128"
#endif

typedef unsigned __int128 u128;
#define MOD UINT64_C(998244353)

static uint64_t rng_state = UINT64_C(0x94C10B10C);
static uint64_t next_u64(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return x;
}
static uint64_t mod_pow(uint64_t a, uint64_t e) {
    uint64_t r = 1;
    while (e) {
        if (e & 1) r = (uint64_t)((u128)r * a % MOD);
        a = (uint64_t)((u128)a * a % MOD);
        e >>= 1;
    }
    return r;
}
static uint64_t eval_mod(const uint64_t *v, size_t n, uint64_t x) {
    uint64_t r = 0;
    for (size_t i = n; i-- > 0;)
        r = (uint64_t)(((u128)r * x + v[i]) % MOD);
    return r;
}
static uint64_t slot_mod(const uint64_t *out, size_t k) {
    u128 v = ((u128)out[2*k + 1] << 64) | out[2*k];
    return (uint64_t)(v % MOD);
}
static int check_small_naive(const uint64_t *a, const uint64_t *b,
                             const uint64_t *out, size_t n) {
    for (size_t k = 0; k < 2*n-1; ++k) {
        u128 sum = 0;
        size_t lo = (k >= n) ? k-(n-1) : 0;
        size_t hi = (k < n) ? k : n-1;
        for (size_t i = lo; i <= hi; ++i)
            sum += (u128)a[i] * b[k-i];
        u128 got = ((u128)out[2*k+1] << 64) | out[2*k];
        if (sum != got) {
            fprintf(stderr, "small exact mismatch at coefficient %zu\n", k);
            return 0;
        }
    }
    return 1;
}
int main(int argc, char **argv) {
    size_t n = 1000000;
    if (argc > 1) {
        char *end = NULL;
        unsigned long long x = strtoull(argv[1], &end, 10);
        if (!end || *end || x < 1 || x > SIZE_MAX/4) {
            fprintf(stderr, "usage: %s [block_coefficients]\n", argv[0]);
            return 2;
        }
        n = (size_t)x;
    }
    const u128 bound = (u128)n * (MOD-1) * (MOD-1);
    if (bound >= (((u128)1) << 128)) {
        fprintf(stderr, "128-bit slot bound exceeded\n");
        return 3;
    }
    if (n > SIZE_MAX/2 || (2*n) > SIZE_MAX/sizeof(uint64_t)) return 3;
    uint64_t *a = calloc(2*n, sizeof(uint64_t));
    uint64_t *b = calloc(2*n, sizeof(uint64_t));
    uint64_t *out = calloc(4*n, sizeof(uint64_t));
    uint64_t *av = malloc(n*sizeof(uint64_t));
    uint64_t *bv = malloc(n*sizeof(uint64_t));
    if (!a || !b || !out || !av || !bv) {
        fprintf(stderr, "allocation failed for n=%zu coefficients\n", n);
        free(a); free(b); free(out); free(av); free(bv);
        return 4;
    }
    for (size_t i=0; i<n; ++i) {
        av[i] = next_u64() % MOD;
        bv[i] = next_u64() % MOD;
        a[2*i] = av[i];
        b[2*i] = bv[i];
    }
    int rc = xc_mul_u64(out, a, 2*n, b, 2*n);
    if (rc != XC_OK) {
        fprintf(stderr, "xc_mul_u64 failed: %d\n", rc);
        free(a); free(b); free(out); free(av); free(bv);
        return 5;
    }
    if (n <= 512 && !check_small_naive(av,bv,out,n)) return 6;

    /* Independent polynomial identity checks at 16 deterministic field points. */
    for (unsigned q=0; q<16; ++q) {
        uint64_t x = (next_u64() % (MOD-1)) + 1;
        uint64_t lhs = 1, rhs;
        uint64_t pa = eval_mod(av,n,x), pb = eval_mod(bv,n,x);
        rhs = (uint64_t)((u128)pa * pb % MOD);
        uint64_t powx = 1, got = 0;
        for (size_t k=0; k<2*n-1; ++k) {
            got = (uint64_t)(((u128)got + (u128)slot_mod(out,k)*powx) % MOD);
            powx = (uint64_t)((u128)powx*x % MOD);
        }
        (void)lhs;
        if (got != rhs) {
            fprintf(stderr, "field evaluation mismatch at point %u\n", q);
            free(a); free(b); free(out); free(av); free(bv);
            return 7;
        }
    }
    printf("MM94 x-cruncher block convolution PASS: n=%zu, input limbs=%zu each, output limbs=%zu, 128-bit slot bound < 2^128, 16 field identities%s\n",
           n, 2*n, 4*n, n<=512 ? ", plus exact naive coefficient check" : "");
    printf("x-cruncher=%s ISA=%s path=%d limb_bits=%d\n",
           xc_version(), xc_active_isa_name(), (int)xc_last_path_used(), xc_last_limb_bits());
    free(a); free(b); free(out); free(av); free(bv);
    return 0;
}
