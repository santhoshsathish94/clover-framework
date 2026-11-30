# MM94 — Polynomial Packing Laboratory

**Status:** kernel milestone / research prototype. This is not yet a 9/4 matrix-multiplication implementation.

## Clover cycle

### 1. Context

This experiment follows the constructive route in Rafael Pass, *Matrix Multiplication from Polynomial Packings: A Constructive and Elementary Proof of \u03c9 \u2264 9/4* (2026-10-30), arXiv:2610.28627.

The constructive paper describes a same-left polynomial packing, its dual, multivariate amplification, interpolation to remove the same-left restriction, role exchanges, and a fixed Strassen-style block identity. It explicitly warns that the hidden constants are enormous. The November 24 OpenAI paper establishes the matching lower bound; it is not the constructive algorithm.

References:
- https://arxiv.org/abs/2610.28627
- https://github.com/openai/math/tree/main/preprints/Matrix-Multiplication-Nine-Fourths-October-2-2026
- https://github.com/openai/math/tree/main/preprints/The-matrix-multiplication-exponent-is-nine-fourths-November-24-2026

### 2. Direction

Build an independently testable C11 implementation in layers:

1. Exact polynomial arithmetic over a documented field/ring.
2. Full-product and middle-product coefficient extraction.
3. Formal-parameter bookkeeping for the \u03b5 degeneration (never approximate it with a floating-point epsilon).
4. Same-left packing encoder/decoder and property tests.
5. Dual packing and multivariate composition.
6. Interpolation that removes the shared-left restriction.
7. Tensor/role-exchange construction of a fixed block identity.
8. Recursive matrix multiplication only after the fixed identity has a machine-checkable correctness certificate.

### 3. Execution

`mm94_lab.c` currently provides:
- modular arithmetic over F_998244353;
- schoolbook polynomial multiplication;
- iterative NTT polynomial multiplication;
- coefficient-window extraction;
- a conventional modular matrix multiplication reference;
- independent cross-checks.

Build and run:

```sh
cc -O3 -march=native -std=c11 -Wall -Wextra -pedantic mm94_lab.c -o mm94_lab
./mm94_lab 128 256
./mm94_lab 64 1024
```

The NTT results are compared coefficient-for-coefficient against schoolbook multiplication. Selected coefficients are also checked with an independent direct oracle. Matrix multiplication is checked using a different loop ordering.

### 4. Outcome

Local verification on the development machine:
- Polynomial length 256: schoolbook and NTT agree; 5 independent coefficient probes pass; middle-window extraction passes.
- Polynomial length 1024: same checks pass.
- Matrix 128x128 over F_998244353: independent loop-order comparison passes.

Observed timings are local kernel measurements only, not a 9/4 exponent result and not a comparison against an optimized BLAS.

### 5. Growth

Next gate: implement the paper's exact same-left primal packing as a formal coefficient-array transformation. Tests must verify every recovered full-product coefficient and every recovered middle-product coefficient for randomized inputs, including boundary lengths and adversarial sparse inputs.

Do not proceed to multivariate packing until the univariate encoder/decoder passes. Do not claim a 9/4 algorithm until the fixed block identity is generated, independently verified, and recursively benchmarked.

## Research guardrails

- The exponent 9/4 is an asymptotic arithmetic-complexity statement, not a 2.25x speedup.
- The constructive paper states that constants are enormous.
- The NTT is only a polynomial multiplication backend; it does not create the 9/4 saving by itself.
- The November 24 lower-bound paper must not be presented as the algorithm construction.
- Any later finite-field implementation must document characteristic and coefficient-field requirements of the identity before claiming it faithfully instantiates the integer/characteristic-zero construction.
