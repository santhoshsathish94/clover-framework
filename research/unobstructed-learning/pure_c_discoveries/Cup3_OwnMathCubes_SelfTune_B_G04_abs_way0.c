#include <stdint.h>

static inline int64_t g0(int64_t x, int64_t y) {
    return (((~y) | (-1)) ? (y - (-x)) : (-x));
}
static inline int64_t g1(int64_t x, int64_t y) {
    return ((2 & 1) - ((-x) - (-y)));
}
static inline int64_t g2(int64_t x) {
    return ((63 | 2) ? (-x) : 2);
}
static inline int64_t g3(int64_t x) {
    if (x < 0) x = (-x);
    int64_t r = x;
    int64_t i = 1;
    int64_t t = 0;
    while (r > x) {
        i = (r + 2);
        r = (r & 2);
        x = (i - 1);
    }
    return x;
}
static inline int64_t g4(int64_t x) {
    return ((63 <= 63) & (1 & g3(x)));
}
static inline int64_t g5(int64_t x) {
    return (g2(x) & x);
}

int64_t f(int64_t x) {
    if (x < 0) x = (-x);
    int64_t r = x;
    int64_t i = 1;
    int64_t t = 0;
    while (r > x) {
        i = (r + 2);
        r = (r & 2);
        x = (i - 1);
    }
    return x;
}
