/* MM94 x-cruncher bridge: first Kronecker-substitution prototype.
 *
 * Each F_p coefficient occupies one base-2^64 digit (one uint64_t limb).
 * This is carry-safe only while min(na, nb) * (P-1)^2 < 2^64.
 * It is intentionally a small-input proof-of-bridge, not a general backend.
 *
 * Build from a checkout with x-cruncher beside clover-framework:
 *   cc -O2 -std=c11 -Wall -Wextra -Wpedantic \
 *      -I../x-cruncher/include research/mm94/mm94_xc_pack.c \
 *      ../x-cruncher/src/xcruncher.c -lm -o mm94_xc_pack
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xcruncher.h"

#define MOD UINT64_C(998244353)
#define MAX_TEST_LEN 18

static uint32_t rng_state = UINT32_C(0x6d2b79f5);
static uint32_t rnd_mod(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (uint32_t)(rng_state % MOD);
}
static uint32_t add_mod(uint32_t a, uint32_t b) {
    uint64_t s = (uint64_t)a + b;
    return (uint32_t)(s >= MOD ? s - MOD : s);
}
static uint32_t mul_mod(uint32_t a, uint32_t b) {
    return (uint32_t)(((uint64_t)a * b) % MOD);
}
static void schoolbook(const uint32_t *a, size_t na,
                       const uint32_t *b, size_t nb, uint32_t *out) {
    memset(out, 0, (na + nb - 1) * sizeof(*out));
    for (size_t i = 0; i < na; ++i)
        for (size_t j = 0; j < nb; ++j)
            out[i + j] = add_mod(out[i + j], mul_mod(a[i], b[j]));
}

/* Coefficients are the little-endian base-2^64 limbs of the packed integer. */
static int packed_mul(const uint32_t *a, size_t na,
                      const uint32_t *b, size_t nb, uint32_t *out) {
    if (na == 0 || nb == 0) return 0;
    size_t overlap = na < nb ? na : nb;
    const uint64_t per_term = (MOD - 1) * (MOD - 1);
    if (overlap > UINT64_MAX / per_term) return 0;
    const uint64_t coefficient_bound = (uint64_t)overlap * per_term;
    if (coefficient_bound == UINT64_MAX) return 0; /* require < 2^64 */
    uint64_t *aa = (uint64_t *)calloc(na, sizeof(uint64_t));
    uint64_t *bb = (uint64_t *)calloc(nb, sizeof(uint64_t));
    uint64_t *cc = (uint64_t *)calloc(na + nb, sizeof(uint64_t));
    if (!aa || !bb || !cc) { free(aa); free(bb); free(cc); return 0; }
    for (size_t i = 0; i < na; ++i) aa[i] = a[i];
    for (size_t i = 0; i < nb; ++i) bb[i] = b[i];
    int rc = xc_mul_u64(cc, aa, na, bb, nb);
    if (rc == XC_OK) {
        for (size_t k = 0; k < na + nb - 1; ++k) {
            /* No carry can enter this limb under the bound above. */
            if (cc[k] > coefficient_bound) {
                rc = XC_ERR_RANGE;
                break;
            }
            out[k] = (uint32_t)(cc[k] % MOD);
        }
    }
    free(aa); free(bb); free(cc);
    return rc == XC_OK;
}

static int one_case(size_t na, size_t nb, int boundary) {
    uint32_t *a = (uint32_t *)calloc(na, sizeof(uint32_t));
    uint32_t *b = (uint32_t *)calloc(nb, sizeof(uint32_t));
    uint32_t *ref = (uint32_t *)calloc(na + nb - 1, sizeof(uint32_t));
    uint32_t *got = (uint32_t *)calloc(na + nb - 1, sizeof(uint32_t));
    if (!a || !b || !ref || !got) return 0;
    for (size_t i = 0; i < na; ++i) a[i] = boundary ? (uint32_t)(MOD - 1) : rnd_mod();
    for (size_t i = 0; i < nb; ++i) b[i] = boundary ? (uint32_t)(MOD - 1) : rnd_mod();
    schoolbook(a, na, b, nb, ref);
    int ok = packed_mul(a, na, b, nb, got);
    if (ok) ok = memcmp(ref, got, (na + nb - 1) * sizeof(uint32_t)) == 0;
    if (!ok) fprintf(stderr, "FAIL na=%zu nb=%zu boundary=%d\n", na, nb, boundary);
    free(a); free(b); free(ref); free(got);
    return ok;
}

int main(void) {
    unsigned cases = 0;
    for (size_t na = 1; na <= MAX_TEST_LEN; ++na) {
        for (size_t nb = 1; nb <= MAX_TEST_LEN; ++nb) {
            if ((na < nb ? na : nb) > 18) continue;
            if (!one_case(na, nb, 0) || !one_case(na, nb, 1)) return 1;
            ++cases;
        }
    }
    printf("MM94/x-cruncher Kronecker bridge: %u shape pairs x 2 input classes PASS\n", cases);
    printf("Field F_%llu; one coefficient per uint64 limb; strict no-carry bound verified.\n",
           (unsigned long long)MOD);
    printf("Scope: bounded prototype only; not yet a general polynomial backend.\n");
    return 0;
}
