#!/usr/bin/env python3
"""Independent oracle for the MM94 primal packing identity (Theorem 3.1).

This is a test oracle, not the implementation under test and not a 9/4 matrix
multiplication algorithm. It checks the telescoping decoder over F_998244353.
"""
import random

MOD = 998244353
def mul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] = (out[i + j] + x * y) % MOD
    return out


def check_case(a, b, c, t, trials=100):
    s = a + b - 1
    assert c * t >= a + 2 * b - 1
    for _ in range(trials):
        A = [random.randrange(MOD) for _ in range(a)]
        Q = [random.randrange(MOD) for _ in range(s)]
        Ps = [[random.randrange(MOD) for _ in range(b)] for _ in range(c + 1)]
        expected = [mul(A, p) for p in Ps]
        blocks = [Q[j * t:(j + 1) * t] for j in range(c)]

        source0, source_eps = [], []
        for j in range(c):
            E0 = [0] * (b + t)
            for k in range(b):
                E0[k] = (E0[k] + Ps[j][k]) % MOD
                E0[k + t] = (E0[k + t] - Ps[j + 1][k]) % MOD
            source0.append(mul(A, E0))
            source_eps.append(mul(A, blocks[j]))

        size = c * t + a + b + t - 2
        W0, Weps = [0] * size, [0] * size
        for j in range(c):
            for k, x in enumerate(source0[j]):
                W0[t * j + k] = (W0[t * j + k] + x) % MOD
            for k, x in enumerate(source_eps[j]):
                Weps[t * j + b + k] = (Weps[t * j + b + k] + x) % MOD

        # First endpoint gives A*P_1. Successive differences recover all
        # remaining full products from W_j = A*P_j - z^t*A*P_(j+1).
        recovered = W0[:s]
        assert recovered == expected[0]
        for j in range(c):
            recovered = [
                ((recovered[k + t] if k + t < s else 0)
                 - (source0[j][k + t] if k + t < len(source0[j]) else 0)) % MOD
                for k in range(s)
            ]
            assert recovered == expected[j + 1]

        # The epsilon lane in the empty coefficient gap is the middle product.
        middle = Weps[s:s + b]
        middle_expected = mul(A, Q)[a - 1:a - 1 + b]
        assert middle == middle_expected


if __name__ == "__main__":
    cycles = 10
    configs_per_cycle = 0
    for cycle in range(cycles):
        # Distinct deterministic seeds make each cycle reproducible and
        # broaden coverage beyond repeatedly replaying one random stream.
        random.seed(0x94C10 + cycle * 0x10001)
        count = 0
        for a in range(1, 9):
            for b in range(1, 9):
                for t in range(1, 5):
                    c = (a + 2 * b - 1 + t - 1) // t
                    check_case(a, b, c, t, trials=25)
                    count += 1
        configs_per_cycle = count
        print(f"cycle {cycle + 1}/{cycles}: PASS ({count} configurations, 25 trials each)")
    print(
        f"primal packing oracle: PASS ({cycles} cycles, "
        f"{cycles * configs_per_cycle * 25:,} randomized cases)"
    )
