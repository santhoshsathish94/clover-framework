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
4. Same-left primal packing encoder/decoder and property tests.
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

`mm94_primal.c` adds a finite-field implementation of the paper's primal telescoping gadget: it encodes (P_j-z^tP_{j+1}+\varepsilon z^bQ^{(j)}), computes the (c) source products, forms the telescoping sum, and attempts to recover the (c+1) full products plus the middle product. Its tests use small parameter sets satisfying (ct\geq a+2b-1). This validates the local gadget only; it does not validate the later multivariate/recursive proof.

### 4. Outcome

Local verification on the development machine:
- Polynomial length 256: schoolbook and NTT agree; 5 independent coefficient probes pass; middle-window extraction passes.
- Polynomial length 1024: same checks pass.
- Matrix 128x128 over F_998244353: independent loop-order comparison passes.\n- Primal packing oracle: 256 parameter configurations × 25 randomized trials = 6,400 randomized cases pass (recorded local result; the expanded CI reruns the committed script).\n- x-cruncher C-to-C bridge: GitHub Actions run [46522837073](https://github.com/santhoshsathish94/clover-framework/actions/runs/46522837073) passed. It checked out Clover and x-cruncher, compiled the committed bridge with AddressSanitizer and UndefinedBehaviorSanitizer, and passed 324 input-shape pairs × 2 coefficient classes.\n- Exact committed primal C harness: compiled and passed all 256 parameter configurations under AddressSanitizer and UndefinedBehaviorSanitizer.\n- Independent Python primal oracle: 15 deterministic cycles are configured, each covering 256 parameter configurations × 25 trials, for 96,000 randomized cases total; latest CI determines pass status.\n- Expanded end-to-end run [46523344905](https://github.com/santhoshsathish94/clover-framework/actions/runs/46523344905) passed all steps, including the x-cruncher C-to-C bridge (324 shape pairs × 2 input classes).

Observed timings are local kernel measurements only, not a 9/4 exponent result and not a comparison against an optimized BLAS.

### 5. Growth

Next gate: run the committed C source itself under sanitizers and add sparse/boundary vectors. Then implement the dual gadget by applying the paper's role exchange \((23)\) to the verified packing maps, with coefficient-index reversal made explicit. Only then compose primal and dual packings in two variables. Resolve the Section 4.1 floor/ceiling issue before implementing the global recurrence.

Do not proceed to multivariate packing until the univariate encoder/decoder passes. Do not claim a 9/4 algorithm until the fixed block identity is generated, independently verified, and recursively benchmarked.


### x-cruncher bridge — bounded first experiment

`mm94_xc_pack.c` is the first isolated integration prototype. It uses Kronecker substitution with one polynomial coefficient per little-endian 64-bit limb, then calls x-cruncher's public `xc_mul_u64` API. This is carry-safe only when

[
\min(n_a,n_b)(p-1)^2 < 2^{64},\qquad p=998244353.
]

For this field the maximum safe overlap is 18 coefficients. The prototype therefore deliberately caps each tested input length at 18; it is not a general-length polynomial backend. The resulting integer limbs are reduced modulo \\(p\\), and the output is compared against MM94's schoolbook field multiplication.

Build from a workspace where `clover-framework` and `x-cruncher` are sibling directories:

```sh
cc -O2 -std=c11 -Wall -Wextra -Wpedantic \
  -I../x-cruncher/include research/mm94/mm94_xc_pack.c \
  ../x-cruncher/src/xcruncher.c -lm -o mm94_xc_pack
./mm94_xc_pack
```

**Current outcome:** the committed C harness was compiled against x-cruncher's `main` source on GitHub Actions with AddressSanitizer and UndefinedBehaviorSanitizer. Run [46522837073](https://github.com/santhoshsathish94/clover-framework/actions/runs/46522837073) passed all 324 shape pairs × 2 input classes (random and all-(p−1) boundary coefficients). This verifies the bounded C-to-C API integration and the no-carry mapping for this test domain; it does not establish a general polynomial backend.

**Next gate:** broaden coefficient packing beyond one 64-bit limb per coefficient only after deriving and testing a multi-limb carry strategy. The expanded workflow also tests the committed primal C implementation and independent Python oracle; do not treat that broader run as passed until its result is inspected.

## Research guardrails

- The exponent 9/4 is an asymptotic arithmetic-complexity statement, not a 2.25x speedup.
- The constructive paper states that constants are enormous.
- The NTT is only a polynomial multiplication backend; it does not create the 9/4 saving by itself.
- The November 24 lower-bound paper must not be presented as the algorithm construction.
- Any later finite-field implementation must document characteristic and coefficient-field requirements of the identity before claiming it faithfully instantiates the integer/characteristic-zero construction.


## Large polynomial-block bridge (new, validation pending)

The earlier 64-bit-slot bridge was intentionally bounded to 18 overlapping terms. It is not the right scaling path for MM94 coefficients. The new `mm94_xc_block.c` encodes each coefficient of `F_998244353` in a 128-bit radix slot (two little-endian `uint64_t` limbs). For a block of (n) coefficients, every raw convolution coefficient is bounded by

[
n(998244352)^2.
]

When this is below (2^{128}), the exact integer product has no carries between coefficient slots. Each output coefficient can then be recovered from two limbs and reduced modulo the field prime. The harness checks small blocks against a direct exact convolution and large blocks with independent polynomial evaluations at 16 deterministic field points.

The new CI target is a 1,000,000-coefficient block (2,000,000 input limbs per operand after trimming the final zero high limb). This is a substantial scale-up from the 18-term bridge and exercises x-cruncher's real multiplication engine. It is still a block-convolution primitive, not a 100M-coefficient polynomial product or the full MM94 matrix multiplication. CI is the first correctness gate; performance on the Ryzen 9 7950X3D / EPYC test machines must be measured separately with the reproducibility harness before making speed claims.
