# Shpilka's explicit 9/4 construction — implementation map

**Source:** Amir Shpilka, *Exposition of OpenAI's Matrix Multiplication in Exponent 9/4 (and an explicit algorithm)*, ECCC TR26-281, 27 October 2026.

- Report: https://eccc.weizmann.ac.il/report/2026/281/
- PDF: https://eccc.weizmann.ac.il/report/2026/281/download/
- Relevant parts: Theorems 1.1–1.2; Sections 3–6; especially Section 6 and Lemma 6.2.

This note records the construction in the paper. It is not a claim that Clover has implemented the resulting algorithm.

## 1. What the explicit theorem actually provides

Theorem 1.2 states that for every \(0<\varepsilon\leq1\), an exact matrix multiplication algorithm can be explicitly constructed with exponent below \(9/4+\varepsilon\), with base matrix size at most

\[
2^{(1/\varepsilon)^{O(1)}}.
\]

The algorithm is obtained by explicitly constructing a restriction

\[
Q(A,A)^{\otimes m}\geq M_n,
\]

then applying the resulting fixed matrix multiplication algorithm recursively.

Here \(Q(a,b)\) is the tensor product of the six permutations of the polynomial multiplication tensor \(C(a,b)\). Its rank is bounded by \((2a-1)^6\). This is not simply an FFT multiplication of polynomials: the proof constructs tensor restrictions/degenerations, handles shared tensor legs, and ultimately extracts a matrix multiplication tensor.

## 2. Finite derivation used in Section 6

The proof first defines a numerical derivation system over pairs \((a,b)\), with four allowed steps:

1. **Baseline:** place \(\max(a,b)\) at \((a,b)\).
2. **Midpoint:** from values \(\alpha,\beta\) at \((a,b-s)\), \((a,b+s)\), place \((\alpha+\beta)/2\) at \((a,b)\).
3. **Tripling:** from \(\alpha\) at \((a,c)\), place \(3\alpha\) at \((a,3c+a-1)\).
4. **Symmetry/restriction:** swap coordinates, or increase either coordinate without decreasing the value.

Lemma 6.2 converts a derivation of \(S\) steps, with all lengths at most \(L\), ending at value \(\phi\geq2\) at \((a,b)\), into an explicit restriction
\[
Q(a,b)^{\otimes m}\geq M_n,
\qquad n^{1/(2m)}\geq\phi/2,
\]
where \(m\) and \(\log n\) are bounded by a polynomial in \(S+\log L\).

The construction behind Lemma 6.2 keeps auxiliary tensors while composing the finite degenerations. It does not merely multiply numerical rate inequalities.

## 3. Explicit parameter schedule

For \(0<\varepsilon\leq1\), Section 6 chooses

\[
q=\left\lceil\frac{16}{\varepsilon^2}\right\rceil,
\qquad A=q2^q.
\]

Start with the baseline value \(q\) at \((q,q)\). Apply Lemma 6.5 exactly \(q\) times, with \(d=1,2,4,\ldots,2^{q-1}\), to move from \((qd,qd)\) to \((2qd,2qd)\).

Lemma 6.5 gives a gain strictly greater than
\[
2^{4/3}\left(1-\frac{1}{2q}\right)
\]
per doubling. Thus the final value \(B\) at \((A,A)\) obeys
\[
B\geq\frac q2\,2^{4q/3}.
\]

The derivation uses at most
\[
S\leq q(2q^2+7q)=O(q^3)
\]
non-baseline steps, and all lengths are less than \(4A\).

Applying Lemma 6.2 gives a restriction
\[
Q(A,A)^{\otimes m}\geq M_n,
\qquad
n^{1/(2m)}\geq B/2\geq\frac q4\,2^{4q/3}.
\]

The rank bound \(R(Q(A,A))\leq(2A-1)^6\) then yields the exponent bound in the paper:
\[
\frac{3\log(2A-1)}{\log(B/2)}
<
\frac{3(q+\log q+1)}{4q/3+\log q-2}
\leq\frac94+\varepsilon.
\]

The base matrix size is bounded by \(n\leq2^{q^{O(1)}}=2^{\operatorname{poly}(1/\varepsilon)}\).

## 4. What this means for an implementation

There are three distinct artifacts to produce; they must not be conflated.

- **Derivation certificate:** the finite DAG/list of baseline, midpoint, tripling, symmetry, and restriction steps. This is compact compared with the full tensor maps and is the first artifact Clover can independently generate and verify.
- **Tensor-restriction certificate:** the explicit coefficient maps for each degeneration, separation, interpolation, and auxiliary tensor composition that turn the derivation into \(Q(A,A)^{\otimes m}\geq M_n\). This is the mathematically substantive construction in Lemma 6.2.
- **Executable base algorithm:** the resulting bilinear rank decomposition of \(M_n\), with exact coefficient representation, plus a recursive executor. This is what can be benchmarked as an actual fast matrix multiplication algorithm.

The paper's \(2^{\operatorname{poly}(1/\varepsilon)}\) bound is an existence/size bound, not a promise that the certificate can be expanded cheaply or that its base algorithm is practical. The construction uses high tensor powers, multinomial selections, degenerations, interpolation, and auxiliary tensors. A proof of a small exponent does not imply low constants or good wall-clock time.

## 5. Clover implementation gates

1. Implement and test the finite derivation DAG independently of tensor code. Check every midpoint/tripling/symmetry/restriction rule and recompute \(q,A,S,B\) with exact rational/integer arithmetic.
2. Implement each single-step tensor construction from Lemma 6.6, including its degree bounds and auxiliary identity factors.
3. Implement Lemma 6.7's composition while retaining the auxiliary tensor \(E\). Verify the rank and size bounds at every node.
4. Implement the interpolation step in Lemma 6.2 and emit an exact rank certificate for the final matrix multiplication tensor.
5. Verify the certificate entry-by-entry over a suitable exact coefficient field.
6. Execute the certificate recursively and only then benchmark it against classical and Strassen baselines.

The current mm94_primal.c, mm94_matrix_primal.c, mm94_xc_pack.c, and mm94_xc_block.c test individual polynomial-packing/convolution components. They do **not** yet implement this Section 6 derivation, the complete tensor restriction, or a 9/4 matrix multiplication algorithm.

## 6. Source-specific distinction

Shpilka's paper explicitly says its Section 6 construction follows the rate-inequality derivation but makes the witnesses explicit. Amanov–van den Berg–Zuiddam give an exposition and all-fields extension using asymptotic-spectrum/rate arguments, but state that they do not give an explicit matrix multiplication algorithm. Pass gives a separate constructive polynomial-packing proof. These are related upper-bound routes, not interchangeable implementations.
