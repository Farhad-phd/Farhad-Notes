PR3 lets MINRES-QLP compute the step of a trust-region method such as `trunk`. It walks along its own iterates and stops at the point where they first leave a ball of radius Δ. That is the same idea as CR with `radius`. On positive definite problems the two return the same step; with negative curvature or a singular system they use different directions.

## 1. The problem being solved

At each outer iteration, a trust-region method minimizes a quadratic model of the objective inside a ball. With A = Hessian and b = −gradient:

  minimize q(s) = ½ sᵀAs − bᵀs  subject to ‖s‖ ≤ Δ.

The ball exists because the model is only trusted near the current point. When A is not positive definite, q may have no minimum at all.

Solving this subproblem exactly is expensive. The classic shortcut is Steihaug–Toint: start a Krylov method at s = 0 and stop as soon as either
- the next iterate would leave the ball, in which case you step to the boundary, or
- the method finds a direction of nonpositive curvature, dᵀAd ≤ 0, along which q can decrease forever, in which case you follow it to the boundary.

CG and CR in Krylov.jl already do this through their `radius` keyword. PR3 adds the same keyword to MINRES-QLP, which also handles singular and indefinite A well.

## 2. Why this makes sense for MINRES-QLP

MINRES-QLP chooses each iterate to make ‖b − Axₖ‖ as small as possible, not q. So it is not obvious that stopping early helps q.

Two results settle this. As long as no nonpositive curvature has been detected:
- ‖xₖ‖ strictly increases with k;
- q(xₖ) strictly decreases with k.

Fong & Saunders (2012) prove this for positive definite A, and Liu & Roosta (2022, Theorem 5) prove it in general.

So the iterates x₀ = 0, x₁, x₂, … move outward while q keeps improving. The first iterate outside the ball tells you where to stop: the point where the segment between the last iterate inside and the first one outside crosses the boundary.

## 3. Three small examples, one for each exit

**Example 1 — positive definite: the path crosses the boundary.** Take A = diag(1, 2) and b = (1, 1). The exact solution is x* = (1, ½), with ‖x*‖ ≈ 1.118.

- MINRES first gives x₁ = 0.6·b = (0.6, 0.6). Here 0.6 = bᵀAb/‖Ab‖² = 3/5, and ‖x₁‖ ≈ 0.85.
- In 2-D, the second iterate x₂ is already x*.
- With Δ = 2, the ball is never left, so the answer is x*, exactly as with `radius = 0`.
- With Δ = 1, x₁ is inside and x₂ is outside. We solve ‖x₁ + σ(x₂ − x₁)‖ = 1, which gives σ ≈ 0.605 and x ≈ (0.842, 0.540).
- q decreases along the path: q(x₁) = −0.66, q(step) ≈ −0.736. The exact minimizer of the subproblem gives about −0.742, so the cheap step is close.

**Example 2 — indefinite: nonpositive curvature.** Take A = diag(−1, 2) and b = (1, 1).

- The linear system's solution is x* = (−1, ½), but q(x*) = +0.25. That is a saddle point of q and worse than not moving at all. So plain MINRES would be useless here.
- MINRES gives x₁ = 0.2·b = (0.2, 0.2), with residual r₁ = b − Ax₁ = (1.2, 0.6).
- At iteration 2, the solver's test c₁γ₂ ≥ 0 fires. Liu & Roosta's Lemma 1 shows this test is equivalent to r₁ᵀAr₁ ≤ 0, and indeed r₁ᵀAr₁ = −0.72, at no extra cost.
- The step goes from x₁ along r₁ to the boundary: with Δ = 1, σ ≈ 0.542 and x ≈ (0.851, 0.525), with q ≈ −1.46.
- r₁ is also a descent direction at x₁, since the gradient of q at x₁ is −r₁.

**Example 3 — singular and inconsistent: q is unbounded below.** Take A = diag(0, 1) and b = (1, 1).

- No x solves Ax = b, and q(s) = ½s₂² − s₁ − s₂ → −∞ as s₁ → +∞.
- Without a radius, MINRES-QLP returns the minimum-length least-squares solution x† = (0, 1), with q = −0.5.
- With Δ = 2, the step goes from x† along d = ±e₁, choosing the sign with bᵀd > 0. It stops at (√3, 1), with q ≈ −2.23.
- In exact arithmetic the curvature test from Example 2 would already fire here, because r₁ = (1, 0) has r₁ᵀAr₁ = 0. In floating point, that value comes out as ±10⁻¹⁷, so either the curvature test or the "inconsistent" test fires first.
- In both cases the step goes along a direction of essentially zero curvature to the boundary. In this example both routes even land on the same point.

## 4. How the code does it

**Tracking ‖xₖ‖ without forming xₖ.** MINRES-QLP keeps revising the last two or three coefficients of xₖ = Wₖtₖ at every iteration. So the vector `x` inside the loop holds only the part whose coefficients are final; the rest is added after the loop. Because the columns of Wₖ are orthonormal when M = I, ‖xₖ‖ is the norm of the coefficient vector tₖ, which is just a few scalars:

```julia
τ̂ₖ₋₁, τ̂ₖ = τₖ₋₁, τₖ                      # coefficients that give xₖ₋₁
...
if radius > 0 && hypot(xNorm_settled, τₖ₋₂, τₖ₋₁, τₖ) > radius
  on_boundary = true
  kcopy!(n, M⁻¹vₖ₋₁, x)                   # this buffer is free now: store xₖ₋₁ in it
  kaxpy!(n, τ̂ₖ₋₁, wₖ₋₁, M⁻¹vₖ₋₁)
  kaxpy!(n, τ̂ₖ, wₖ, M⁻¹vₖ₋₁)
end
```

**Exit 1 (crossing), after the loop.** This moves along the segment from xₖ₋₁ toward xₖ. `to_boundary` solves the quadratic ‖x + σd‖ = Δ for σ.

```julia
xₖ₋₁ = M⁻¹vₖ₋₁
kaxpy!(n, -one(FC), xₖ₋₁, x)                                       # x ← xₖ − xₖ₋₁
σ = maximum(to_boundary(n, xₖ₋₁, x, p, radius; xNorm2 = xNorm^2))
kaxpby!(n, one(FC), xₖ₋₁, σ, x)                                    # x ← xₖ₋₁ + σ(xₖ − xₖ₋₁)
```

**Exit 2 (nonpositive curvature), inside the loop.** `npc_dir` already holds the direction detected at iteration k, b − Axₖ₋₁:

```julia
if cγ ≥ 0
  if radius > 0
    iter ≥ 3 && kaxpy!(n, τₖ₋₁, wₖ₋₁, x)   # x ← xₖ₋₁
    iter ≥ 2 && kaxpy!(n, τₖ, wₖ, x)
    σ = maximum(to_boundary(n, x, npc_dir, p, radius; xNorm2 = xNorm^2))
    kaxpy!(n, σ, npc_dir, x)               # x ← xₖ₋₁ + σ·npc_dir
```

**Exit 3 (inconsistent), after the loop.** The last column w̄ₖ satisfies ‖Aw̄ₖ‖ = |μ̄ₖ| ≈ 0, so it is a zero-curvature direction. Its sign is chosen so that q goes down:

```julia
kcopy!(n, npc_dir, wₖ)
kdotr(n, b, wₖ) < 0 && kscal!(n, -one(FC), npc_dir)
σ = maximum(to_boundary(n, x, npc_dir, p, radius; xNorm2 = xNorm^2))
kaxpy!(n, σ, npc_dir, x)
```

**Safeguards:**
- **Rounding:** if rounding (loss of orthogonality) makes ‖tₖ‖ underestimate ‖xₖ‖ and the final point lands outside the ball, it is scaled back onto the boundary.
- **Status:** the status is set from the point actually returned.
- **Residual history:** the last residual-history entry is updated with closed-form formulas, so it costs no extra multiplications by A.

## 5. Is it similar to CR?

Yes in spirit. On positive definite A it gives exactly the same answer: in exact arithmetic MINRES and CR generate the same iterates, and CR's update "x + α·p, capped at the boundary" lands on the same segment point. PR3's tests check `x ≈ x_cr` on positive definite problems.

They differ when curvature is nonpositive or A is singular, because CR has an extra vector to work with:

| | CR (`cr.jl`) | MINRES-QLP (PR3) |
|---|---|---|
| Directions available | search direction p and residual r | only the residual; no p |
| Curvature test | computes both pᴴAp and rᴴAr | certificate c₍ₖ₋₁₎γₖ ≥ 0, a by-product of the iteration |
| At nonpositive curvature | goes to the boundary along p or along r, whichever lowers q more | always along the residual b − Axₖ₋₁, as Liu & Roosta prescribe |
| Singular, inconsistent A | special case when pᴴAp ≈ 0 | steps from the minimum-length solution along ±w̄ₖ |
| ‖x‖ | computed with `knorm` each iteration | from the coefficients, ‖tₖ‖ |
| Preconditioner M | supported | not yet (raises an error) |

Example 2 shows the difference concretely:
- Both methods have the same x₁.
- At the next iteration CR finds negative curvature along both p and r.
- Going to the boundary along p reaches (1, 0) with q = −1.50; along r it would get −1.46. So CR picks p.
- MINRES-QLP has only r and gets −1.46.
- The exact minimizer is about −1.62.

So CR can do slightly better there, while MINRES-QLP's strengths are singular and ill-conditioned Hessians, where it returns the minimum-length solution and stays stable.

References: Fong & Saunders, *SQU J. Sci.* 17 (2012); Liu & Roosta, *SIAM J. Optim.* (2022), doi:10.1137/21M143666X; Choi, Paige & Saunders, *SIAM J. Sci. Comput.* 33 (2011), doi:10.1137/100787921. CR's trust-region logic is from Dahito & Orban, *SIAM J. Optim.* (2019).

 