# Stability of filtered project ADE

The resident `corrected` and `hodge` operators apply a nonlocal filter to
the curl and a local trapezoidal correction to the polarization. For
active project poles and a nonidentity fit the following limits apply.

* Use closed boundaries. The energy estimate below excludes CPML, including
  frozen dispersion in the CPML cells.
* If the electric filter differs from the identity, one project material
  must own every electric sample. A passive inclusion can be unstable.
* A magnetic filter alone allows localized project poles on a closed grid.

Ownership here means the sampled material after overlaps have been resolved.
The ordinary Yee path, the zero fit and the separately supplied lossless
`Lorentz` weights have their own admission rules. See [HODGE.md](../HODGE.md).

## Coupled bound

Let $d=c\Delta t/h$, $D=\operatorname{diag}(1/\epsilon_\infty)$,
$K=D^{1/2}K_0D^{1/2}$ and $N=N_0$. Write $C$ for the forward Yee curl
in cell units and $C^*$ for its adjoint on the unconstrained edges.
A state contains $E^n$, $H^{n+1/2}$ and each pole's $P^n$ and
$Q^n=\Delta t\,\partial_t P^n$. Use a prime for the next state,
$\Delta x=x'-x$ and $\bar x=(x'+x)/2$. A pole has
$r_j=(\omega_j\Delta t)^2$, $s_j=A_j\Delta t^2>0$ and
$g_j=\gamma_j\Delta t\ge 0$ for strength $A_j$ and damping $\gamma_j$.
$B_j$ scatters its samples onto the electric grid. The source-free
equations are

$$
\begin{aligned}
\Delta E+D\sum_j B_j\Delta P_j &= d K C^* H, &
\Delta H &= -d N C E',\\
\Delta P_j &= \bar Q_j, &
\Delta Q_j &= s_j B_j^* \bar E - r_j \bar P_j - g_j \bar Q_j .
\end{aligned}
$$

For a single uniform material, $B_j=I$ and
$K^{-1}D=K_0^{-1}$. Set $W_j=K_0^{-1}$. With an identity electric
filter, even a localized pole satisfies $K^{-1}D B_j=B_j W_j$ with
$W_j=I$. This equality matches the work of the field to that of the
pole. A spatially localized pole and a nonlocal electric filter can
violate it.

With $\|v\|_M^2=v^* Mv$, the staggered energy is

$$
\mathcal E =
\|E\|_{K^{-1}}^2 + \|H\|_{N^{-1}}^2
+ d\,\operatorname{Re}(H^* C E)
+\sum_j \frac{\|Q_j\|_{W_j}^2+r_j\|P_j\|_{W_j}^2}{s_j}.
$$

Pair the two field equations with $2K^{-1}\bar E$ and
$2N^{-1}\bar H$. The curl terms give the negative change of the cross
term. Pairing the current equation with $2W_j\bar Q_j/s_j$ cancels
the polarization work, leaving

$$
\mathcal E'-\mathcal E =
-2\sum_j \frac{g_j}{s_j}\|\bar Q_j\|_{W_j}^2\le 0.
$$

The field block is positive definite when
$d^2\|N^{1/2} C K^{1/2}\|_2^2/4<1$ by completing the square.
The existing `Fit.cfl()` bounds this ratio by the product of
$d^2/4$, the maximum symbol of $K_0$ and an upper bound on
$\|C^* N_0 C\|_2$, since $\epsilon_\infty\ge1$. Periodic and Bloch
seams use the corresponding spatial frequencies. Physical PEC cuts
restrict the field to zero tangential electric data, so extending by
zero adds no curl beyond the wall. An antisymmetric wall represents
a reflection of the restricted fields. The estimate concerns undriven
fields and pole currents. A Drude pole has $r_j=0$, so its absolute
polarization has no restoring energy.

## Independent FP64 comparison

[The test](../../tests/test_filtered_ade_reference.py) takes the exact
$k_z=0$ transverse-electric subspace of a periodic 5 × 6 × 5 grid with
a 60 nm cell width. It builds $C=[-D_y,D_x]$ from periodic differences
and evaluates the filter polynomials on $D_x^*D_x$ and $D_y^*D_y$.
Solving the simultaneous equations as $L u'=R u$ gives one dense
amplification matrix. The test uses the project waveform and a single
soft $E_x$ line applied between the material solve and the magnetic
step. The short drive excites high spatial and temporal frequencies to
stress stability. This test measures agreement with the discrete
equations, without making a continuum accuracy claim.

The table gives relative L2 errors for a CPU FP64 run of `corrected`
against that matrix. The tests apply the same limits to both operators,
including the CUDA graph cases with fused ADE enabled and disabled.

| Material and filter | Steps | Final E | Final H | Full Ex trace |
| --- | ---: | ---: | ---: | ---: |
| Uniform damped Drude and Lorentz, GENERAL | 96 | 1.2591e-14 | 1.1300e-14 | 3.5579e-15 |
| Localized Lorentz, magnetic part of GENERAL | 96 | 3.7263e-15 | 6.4208e-15 | 8.2702e-16 |
| Uniform lossless Lorentz, GENERAL | 8,192 | 7.3525e-13 | 6.3384e-13 | 5.1108e-13 |

For the last row the peak absolute trace was 1.28678 in the first 512
steps and 1.24870 in the last 512. Run the CPU tests with
`python -m pytest -q tests/test_filtered_ade_reference.py -m 'not cuda'`.
On a CUDA host with CuPy, omit the marker filter and add `--gpu-required`.

## Why the electric filter needs a guard

Use the lossless material from the last row with $\epsilon_\infty=4$,
$r=0.4$, $\Delta\epsilon=10$ and $g=0$. Put it only in column
$(x,y)=(2,2)$, indexed from zero with cell sampling, and leave vacuum
elsewhere. With both filters from `GENERAL`, the vacuum CFL bound is
0.9799984558 yet the coupled matrix has spectral radius 1.0020190041.
The positive log growth per step is 0.0020169686. In a CPU FP64 run
before the guard, successive 500-step peaks of the absolute $E_x$
trace were 1.800, 1.884, 2.289, 3.561, 7.073, 17.64, 46.28, 125.8,
342.1 and 923.5. The dense reference reproduces the growth independently.
The regression checks the unstable eigenvalue and requires the public
solver to reject this case before advancing the fields.
