#include <stdint.h>

static inline int64_t g0(int64_t x, int64_t y) {
    return (x + y);
}
static inline int64_t g1(int64_t x, int64_t y) {
    return ((~y) - (~x));
}
static inline int64_t g2(int64_t x) {
    return (((~x) >= (-1)) ? (-x) : (-x));
}
static inline int64_t g3(int64_t x) {
    if (x < 0) x = (-x);
    int64_t r = x;
    int64_t i = 1;
    int64_t t = 0;
    while (x > r) {
        if ((x & 2) == 0) return 1;
        x = (x - x);
        x = (1 + t);
    }
    return x;
}
static inline int64_t g4(int64_t x) {
    return ((3 - ((int64_t)((uint64_t)x >> 63))) ? (g3(x) & 1) : 1);
}
static inline int64_t g5(int64_t x) {
    return ((x & (-x)) | (3 == (!x)));
}

int64_t f(int64_t x) {
    if (x < 0) x = (-x);
    int64_t r = x;
    int64_t i = 1;
    int64_t t = 0;
    while (x > r) {
        if ((x & 2) == 0) return 1;
        x = (x - x);
        x = (1 + t);
    }
    return x;
}
