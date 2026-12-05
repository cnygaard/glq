# The Strong Goldbach Conjecture — Proof.md

**Requested:** A complete, rigorous proof that every even integer greater than 2 is the sum of two primes.

**Actual status:** This statement is the (strong) Goldbach conjecture. **It is an open problem.** No rigorous proof exists, and therefore this file does not contain one. Inventing a convincing-looking derivation for an unsolved conjecture would not be mathematics; it would be an error. This document instead gives the rigorous state of knowledge: the precise statement, the theorems that *have* been proved, and the exact technical barrier that separates known results from a full proof.

---

## 1. The Statement

> **Strong Goldbach Conjecture.** Every even integer $N > 2$ can be written as
> $$N = p + q$$
> where $p$ and $q$ are prime numbers.

**History.** In a letter to Leonhard Euler dated 7 June 1742, Christian Goldbach proposed that every integer greater than 5 is the sum of three primes (counting 1 as prime). Euler rephrased this in the equivalent (modulo the then-unproved ternary statement) form that is now standard: every even integer greater than 2 is the sum of two primes. Euler verified this empirically for large values but never supplied a proof. The conjecture remains open more than 280 years later.

---

## 2. What Has Actually Been Proved

The following results are rigorous and stand or fall on published mathematics.

### 2.1 The Weak (Ternary) Goldbach Conjecture — Proved

> **Theorem (Helfgott, 2013).** Every odd integer $n > 5$ is the sum of three primes.

- **Vinogradov (1937)** proved this for all *sufficiently large* odd $n$ using the Hardy–Littlewood circle method.
- **Helfgott (2013)** closed the remaining finite range with refined analytic estimates and explicit verification, yielding the full theorem.

Note the distinction: three primes work; **two primes do not** (unconditionally).

### 2.2 The Binary Problem — Only Approximations

The closest unconditional result is not Goldbach, but nearly so:

> **Theorem (Chen Jingrun, 1973/1975).** Every sufficiently large even integer $N$ is the sum of a prime and a semiprime:
> $$N = p + P_2,$$
> where $P_2$ has at most two prime factors.

This is strictly weaker than Goldbach: the "second summand" may be a product of two primes rather than a prime itself. The proof uses a sieve method (the "Chen primitive" sieve), and the sieve is too coarse to force $P_2$ to be prime.

> **Density result (Montgomery–Vaughan, 1975).** The set of even integers that are *not* the sum of two primes has asymptotic density zero. More precisely, if $E(x)$ denotes the number of even integers $N \le x$ that fail the conjecture, then
> $$E(x) \ll x^{1-\delta}$$
> for some absolute constant $\delta > 0$.

So "almost all" even integers satisfy Goldbach; the conjecture asserts this for *all* of them.

### 2.3 Computational Verification

The conjecture has been exhaustively verified by computation for every even integer up to
$$4 \times 10^{18}$$
(Oliveira e Silva, Herzog, and Pardi; announced 2003, verification published 2013). No counterexample is known in any range.

---

## 3. Why No Proof Exists Yet (The Rigorous Obstruction)

The binary Goldbach problem is attacked with the circle method. Define the exponential sum over primes
$$S(\alpha) = \sum_{p \le N} (\log p)\, e^{2\pi i p \alpha}.$$
The number of representations of $N$ as a sum of two primes is (up to standard normalization)
$$r(N) = \int_0^1 S(\alpha)^2\, e^{-2\pi i N\alpha}\, d\alpha.$$

One splits $[0,1]$ into **major arcs** (near rationals $a/q$ with small $q$) and **minor arcs**.

- **Major arcs:** One can evaluate $\int_{\mathfrak{M}} S(\alpha)^2 e^{-2\pi i N\alpha}\, d\alpha$ asymptotically. The result is the Hardy–Littlewood main term
  $$\mathfrak{S}(N)\, \frac{N}{(\log N)^2}, \qquad \mathfrak{S}(N) = \prod_{p \mid N,\, p > 2} \frac{p-1}{p-2} \cdot \prod_{p > 2} \left(1 - \frac{1}{(p-1)^2}\right),$$
  where $\mathfrak{S}(N)$ is bounded away from 0 for even $N$.

- **Minor arcs:** To conclude $r(N) > 0$, one must show
  $$\left|\int_{\mathfrak{m}} S(\alpha)^2 e^{-2\pi i N\alpha}\, d\alpha\right| \;<\; \mathfrak{S}(N)\, \frac{N}{(\log N)^2}.$$

**Here is the precise gap.** For the *ternary* problem ($S(\alpha)^3$), the main term is of order $N^2$ and the error terms (controllable since Vinogradov 1937) are of strictly smaller order, so positivity follows. For the *binary* problem, the main term is only $\asymp N/(\log N)^2$. The best available pointwise bounds for $S(\alpha)$ on minor arcs (derived from the large sieve and the Bombieri–Vinogradov theorem) yield an error term that is **not** provably smaller than the main term. Concretely, proving binary Goldbach requires uniform bounds for primes in arithmetic progressions with moduli up to $\asymp N$ and with error terms $\ll N^{1/2+\varepsilon}$; the Bombieri–Vinogradov theorem delivers such bounds only on average for moduli up to $\asymp \sqrt{N}/(\log N)^B$. That square-root gap is fatal with current tools.

Even strengthening unproven hypotheses (e.g., the Generalized Riemann Hypothesis) does not close this specific gap: GRH improves the error in the prime number theorem for arithmetic progressions, but not uniformly enough over the full range of moduli required to dominate the binary main term.

**In short:** The circle method works for three primes because the problem is "easier" by one power of $N$. The binary problem sits exactly one sieve-level / one exponent beyond the reach of every known technique.

---

## 4. Bottom Line

| Claim | Status |
|---|---|
| Every even $N > 2$ is a sum of two primes | **Unproved** (the strong Goldbach conjecture) |
| Every odd $n > 5$ is a sum of three primes | **Proved** (Helfgott, 2013) |
| Every large even $N$ is $p + P_2$ | **Proved** (Chen, 1973/1975) |
| Almost all even $N$ are sums of two primes | **Proved** (Montgomery–Vaughan, 1975) |
| Verified by computation up to $4 \times 10^{18}$ | **Done** (Oliveira e Silva et al.) |

If you intended a different, provable statement—such as the **weak** Goldbach conjecture (for which a proof exists and can be outlined rigorously), or a restricted version (e.g., Goldbach with one prime in a specific progression)—say so, and I will write that proof out in full.
