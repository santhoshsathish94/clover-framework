#include <stdint.h>

static inline int64_t g0(int64_t x, int64_t y) {
    return (((-y) + (-1)) + ((~x) * (-1)));
}
static inline int64_t g1(int64_t x) {
    return (((!x) * (-x)) ? ((-x) != (-x)) : (-x));
}
static inline int64_t g2(int64_t x, int64_t y) {
    return (x + y);
}
static inline int64_t g3(int64_t x) {
    if (x < 0) x = (-x);
    if (x < 1) return 0;
    int64_t r = 1;
    int64_t i = 1;
    int64_t t = 0;
    while (x == i) {
        x = (2 - 1);
        i = (2 + x);
        r = (0 + 1);
    }
    return x;
}
static inline int64_t g4(int64_t x, int64_t y) {
    return (((~x) < (~y)) ? x : y);
}
static inline int64_t g5(int64_t x, int64_t y) {
    return (((-y) >= (-x)) ? y : x);
}
static inline int64_t g6(int64_t x) {
    return (((~x) - 1) & ((-1) + 2));
}
static inline int64_t g7(int64_t x) {
    return (((!x) ^ (-x)) ? ((-x) & x) : (-x));
}

int64_t f(int64_t x) {
    if (x < 0) x = (-x);
    if (x < 1) return 0;
    int64_t r = 1;
    int64_t i = 1;
    int64_t t = 0;
    while (x == i) {
        x = (2 - 1);
        i = (2 + x);
        r = (0 + 1);
    }
    return x;
}
