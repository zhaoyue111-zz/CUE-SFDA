# HCDC theory and numerical validation

## Scope

These are established Soft Dice properties applied to aligned probability views; they are not claimed as a new mathematical theorem.  The proposed research contribution, if supported, must come from the hierarchical use and empirical evidence.

## Definitions and optima

For fixed `p>0`, `d_linear=2pq/(p+q)` has derivative `2p²/(p+q)²>0`; it is monotone in `q`, so its maximum on `[0,1]` is at `q=1`, not generally at `q=p`.

For `d_square=2pq/(p²+q²)`, `(p-q)²>=0` implies `2pq<=p²+q²`, hence `0<=d_square<=1`, with equality 1 at `p=q` when the denominator is nonzero.

For `d_A=2pq/(p²+q²+epsilon)`, differentiating in `q` gives an interior maximum at `sqrt(p²+epsilon)`, clipped to 1.  Thus denominator-only smoothing shifts the optimum.  For `d_B=(2pq+epsilon)/(p²+q²+epsilon)=1-(p-q)²/(p²+q²+epsilon)`, every positive epsilon preserves the unique optimum `q=p`; it also defines `d_B(0,0)=1`.

The numerical grid checks epsilons `1e-8, 1e-6, 1e-4, 1e-2`; maximum argmax discretization error was 4.99e-05.  Preserving the optimum location does **not** preserve numeric values or rankings across different `(p,q)` pairs; see `epsilon_sensitivity.csv`.

## Global/local link

Without smoothing, pair-specific weights `w_v=p_v²+q_v²` give `D_global=sum(w_v*C_v)/sum(w_v)`.  For global smoothing epsilon, assigning `epsilon_v=epsilon_global/N` gives `w_v=p_v²+q_v²+epsilon_v` and recovers a single global epsilon exactly.  A plain spatial average of the already pair-averaged consistency map is not this aggregation.

The random, constructed 5×5, and real-cache checks in `global_local_equivalence.csv` have maximum absolute error 4.44e-16.  Kernel `1×1×1` equality is also unit-tested.  A whole-volume local window has the same pair formula as Global Dice when its support and smoothing convention match; boundary-centered output locations are not all whole-volume windows, so code should compute Global Dice directly for that endpoint.

## Important failure mode

All-empty views are perfectly consistent under symmetric smoothing, although a lesion case may be completely wrong.  Image-level use therefore retains an empty-aware gate; voxel-level detection cannot infer a missed lesion outside all view foregrounds from consistency alone.
