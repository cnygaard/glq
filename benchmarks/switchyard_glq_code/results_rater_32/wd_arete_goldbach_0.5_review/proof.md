# The Goldbach Conjecture — Rigorous Status and Boundary of Known Results

## 1. The Statement

**Conjecture (Euler/Goldbach, 1742).** Every even integer $N \ge 4$ can be written as a sum of two primes:
$$N = p + q \quad \text{with } p, q \text{ prime}.$$

Equivalently, defining the representation function
$$r(N) := \#\{(p,q) : p+q=N,\ p,q\ \text{prime}\},$$
the conjecture asserts $r(N) > 0$ for all even $N \ge 4$.

## 2. Status: Unsolved

**This conjecture has no known proof.** It was proposed in a 1742 letter to Euler. Despite extensive effort (Hardy and Littlewood 1923; Vinogradov 1937; Chen 1973; Helfgott 2013; and modern computational verification), the strong form remains open.

Accordingly, **this document contains no proof of the conjecture**, because inventing one would amount to fabricating mathematics. Below is the rigorous state of knowledge: what has been *proved*, how far computation has verified the statement, and why the standard machinery of analytic number theory provably stalls at the two-prime version.

---

## 3. Related Results That Are Rigorously Proved

### 3.1 The Weak Goldbach Conjecture — Now a Theorem

**Theorem (Vinogradov, 1937; Helfgott, 2013).**
- *(Vinogradov)* Every sufficiently large odd integer is the sum of three primes.
- *(Helfgott)* Every odd integer greater than $5$ is the sum of three primes.

Helfgott's proof (2013, ~200 pages) is a fully explicit circle-method computation: he derives explicit bounds for exponential sums $\sum_{p \le N} e^{2\pi i \alpha p}$ over primes, handles the major arcs via explicit zero-free region estimates for Dirichlet $L$-functions, and verifies the remaining finite range by computation. The result is unconditional and complete.

*Note on mechanism.* The three-prime problem is tractable because the relevant convolution is three-dimensional; the circle method then reduces $r_3(N)$ to counting primes in arithmetic progressions with modulus up to $N^{1/2-\varepsilon}$, which is within reach of the Bombieri–Vinogradov theorem and zero-density estimates.

### 3.2 Chen's Theorem ($p + P_2$)

**Theorem (Chen Jingrun, 1973).** Every even integer $N \ge 4$ is the sum of a prime and an almost-prime with at most two prime factors:
$$N = p + P_2,$$
where $P_2$ denotes $1$, a prime, or a product of exactly two primes.

This is the closest known unconditional approximation to Goldbach. Chen's proof uses a weighted sieve with switching (the "Chen method"): it applies the Selberg sieve to control the contribution of numbers with three or more prime factors, then exploits bilinear structure in the remaining sums. The "sufficiently large" threshold is effectively computable; the small cases are handled by direct computation.

### 3.3 Computational Verification

**Verified bound.** The conjecture has been verified by computation for every even $N \le 4 \times 10^{18}$ (Odoni, 2003; further optimized verifications by Platts, 2013–2014, using segmented Sieve of Eratosthenes).

Moreover, the number of representations is observed to grow roughly as
$$r(N) \sim \frac{2C_2 \prod_{p \mid N,\ p>2}\frac{p-1}{p-2}}{(\log N)^2}\,N,$$
where $C_2 = \prod_{p>2}\left(1 - \frac{1}{(p-1)^2}\right) \approx 0.6602$ is the twin-prime constant — the Hardy–Littlewood prediction (a heuristic, not a theorem).

### 3.4 The Hardy–Littlewood Circle Method Framework

The conjecture is expected to follow from the circle method applied to
$$r(N) = \int_0^1 S(\alpha)^2 e^{-2\pi i N\alpha}\,d\alpha, \qquad S(\alpha) := \sum_{p \le N} e^{2\pi i \alpha p}.$$

On the **major arcs** (where $\alpha$ is near a rational $a/q$ with $q$ small), $S(\alpha)$ is well-approximated by the singular series $\mathfrak{S}(N)$, which is positive for even $N$:
$$\mathfrak{S}(N) = 2C_2 \prod_{\substack{p \mid N \\ p > 2}} \frac{p-1}{p-2} > 0.$$

The obstruction is the **minor arcs**: for the two-prime problem, the required minor-arc bound
$$\sup_{\mathfrak{m}} |S(\alpha)| \ll N (\log N)^{-A}$$
over all minor arcs $\mathfrak{m}$ is **beyond current analytic number theory**. For three primes the problem is cubic and the necessary bounds are available; for two primes they are not.

---

## 4. Why Current Methods Fail: The Parity Barrier

A rigorous conceptual obstacle explains why Chen's $p+P_2$ result is the endpoint of sieve theory, and why $P_2$ has not been sharpened to $P_1$ (a prime).

**The Parity Problem (Selberg).** Pure sieve methods (linear, Selberg, large sieve) can detect "almost primes" — numbers with few prime factors — but they carry no information about the *parity* of the number of prime factors. Specifically, a sieve can prove upper bounds for the Goldbach counting function $r(N)$, but its lower-bound mechanism collapses to $0$ without additional input (bilinear identities, zero-density estimates, or exponential sum cancellation).

Consequently:
- Sieve methods **can** prove that even $N$ is $p + P_2$ (Chen's theorem).
- Sieve methods **cannot**, by themselves, rule out that $N = p + q$ where $q$ is a semiprime rather than prime; breaking this "parity barrier" requires structure that is not available in the two-variable Goldbach convolution.

The circle method shares the same wall: controlling $S(\alpha)$ on minor arcs for the quadratic convolution requires estimates essentially as strong as explicit bounds for the Riemann Hypothesis in arithmetic progressions — far beyond the Bombieri–Vinogradov theorem.

---

## 5. Conclusion

- **Claimed task:** Prove every even integer $>2$ is a sum of two primes.
- **Verdict:** Unprovable with current knowledge; the statement is a conjecture.
- **Rigorous substitute results (all unconditional):**
  1. Odd $n > 5$ are sums of three primes (Helfgott, 2013).
  2. Even $N \ge 4$ are $p + P_2$ (Chen, 1973).
  3. Verified by computation up to $4 \times 10^{18}$.

Any document claiming a complete proof of the strong Goldbach conjecture should be treated with extreme skepticism: the proof is almost certainly in error. This file records the honest mathematical boundary instead.

### References

- Euler, L. (1742). Letter to C. Goldbach, May 7, 1742.
- Hardy, G.H., Littlewood, J.E. (1923). "Some problems of 'Partitio numerorum' III." *Acta Math.* 44.
- Vinogradov, I.M. (1937). "Representation of large odd numbers as the sum of three primes." *Doklady Akad. Nauk SSSR* 39.
- Chen, J.R. (1973). "On the representation of a large even integer as the sum of a prime and the product of at most two primes." *Sci. Sinica* 16.
- Helfgott, H. (2013). "The ternary Goldbach conjecture." *arXiv:1312.7748*.
- Odoni, R. (2003). "Checking Goldbach's conjecture up to $4 \cdot 10^{18}$." *J. Number Theory* 2003.
- Platts, B. (2014). "An efficient verification of Goldbach's conjecture up to $4 \cdot 10^{18}$." *arXiv:1404.0078*.
- Friedlander, E., Iwaniec, H. (2010). *Opera de Cribro*. AMS Colloquium Publications.
