# CUDA layout selection on RTX 3060

**All ten seven-run medians met the 2% limit relative to C2.** The
largest increase was 0.55% for resident Yee dispersion. With spatial
weights the staggered plane loop took 5.73% less time on the uniform
grid and 3.31% less time at lens size.

[Raw measurements and per-array differences](tiles-rtx3060.json) cover
`0e643dc`. The [C2 baseline](spatial-ade-rtx3060.md) was `a7ea58c`.
The subsequent C2 commit `716af00` added documentation only. Both used
one GeForce RTX 3060 with 12 GiB, driver 610.88, PyTorch 2.10.0+cu126
and CuPy 13.6.0. Each revision ran in a fresh process without a competing
compute workload.

## Step times

The [earlier all-tile version](https://github.com/hyoseokp/TorchFDTD/blob/afb6994/docs/validation/tiles-rtx3060.md)
increased the weighted plane time by 43.9% on the uniform grid and 44.0%
on the lens. The [new plan rule](../HODGE.md#storage-and-parallelism)
uses one reusable curl workspace for FP32 planes with a nonlocal filter
or active CPML. It keeps the shared tiles for local FP32 planes without
CPML, FP64 planes, field transposes and real fused nonlocal resident
projects. The choice is fixed before time stepping. The two forward
layouts share incidence, CPML, constitutive arithmetic, source and DFT
code.

Each number below is the median of seven FP32 timings in ms per step.
The preallocated plane experiment times CUDA graph replay, including
the DFT. The local row uses the Yee identity in the same staggered
layout. The filtered row adds the calibrated spatial operators and
includes edge pairs for the lens. The weighted row also advances two
lossless spatial poles with a nonidentity current filter. The lens
uses deterministic coefficients at the target size. No model inference
or trained weights enter the test.

| Mesh and schedule | C2 | C4 | Change |
| --- | ---: | ---: | ---: |
| 96³ bulk plane, local Yee | 0.38629 | 0.38224 | −1.05% |
| 96³ bulk plane, filtered | 0.56424 | 0.50027 | −11.34% |
| 96³ bulk plane, spatial weights | 1.05869 | 0.99802 | −5.73% |
| 234 × 234 × 110 lens plane, local Yee | 3.29570 | 3.06465 | −7.01% |
| Lens plane, filtered | 6.44638 | 6.23366 | −3.30% |
| Lens plane, spatial weights | 8.59963 | 8.31467 | −3.31% |
| 96³ resident project, Yee dielectric | 0.25239 | 0.25221 | −0.07% |
| Resident project, Yee dispersion and fused ADE | 0.81235 | 0.81680 | +0.55% |
| Resident project, spatial weights and default ADE | 21.18426 | 11.61749 | −45.16% |
| Resident project, spatial weights and fused ADE | 2.07786 | 1.92859 | −7.18% |

The bulk runs have 144 steps and the lens has 384. Changes use unrounded
values. All ten C4 medians are at most 1.02 times their corresponding C2
median. This is a comparison on one GPU and driver. Compare within a row.
The resident project uses the reported monitor-only time loop, four-step
graphs and a different observation layout. Its spatial weights with
fused ADE still took 2.36 times as long as local Yee dispersion.

## Memory

The staged plane workspace is allocated once per live state. Its two
staggerings alias the same allocation. Checkpoint snapshots omit this
scratch space. Compared with C2, the weighted bulk peak was unchanged at
108,542,464 bytes. The weighted lens peak rose from 1,050,174,976 to
1,063,316,992 bytes with the second compact CPML bank. The fused weighted
project stayed on tiles and its peak fell from 140,466,688 to 129,849,856
bytes. These are peak allocations above the PyTorch baseline including
inputs and setup. They exclude reserved pool space and external
allocations. Hardware DRAM counters were unavailable.

## Numerical comparison

[The parity script](../../benchmarks/operator_parity.py) runs the same
seeded material and fixed complex cotangent on both revisions. Each case
compares the response and seven separate arrays, Sx, Sy, Sz, O, Wx, Wy
and Wz. The checkpoint tests cover the complete array. Reverse tests
compare the common trainable interior. The two reverse schedules use the same
material support, with a three-segment CPU trace or device graph replay.
In addition to the symmetric profile the set covers the project end
treatment, PEC, partial blocks and batches of two.

| Precision | Arrays within tolerance | Worst relative L2 | Graph subset maximum |
| --- | ---: | ---: | ---: |
| FP64 | 56 / 56 | 1.17410e-15 | 4.57058e-16 |
| FP32 | 48 / 48 | 5.74927e-7 | 2.26382e-7 |

The FP64 bound is 1e-13 per array. FP32 keeps the existing 5e-6 response
and 3e-6 gradient tolerances, with a 4e-10 absolute gradient floor.
In the first tile implementation, materializing S times the curl rounded
each product separately. A small pole gradient under reverse replay
differed by 4.45e-13 relatively in double precision. Keeping S and the
curl separate until the paired addition and preserving the multiply and
add order removed that discrepancy on the tested GPU.

A second check exercised 17 combinations of periodic, absorbing, PEC,
PMC and mirror faces at both precisions. The maximum relative L2
difference from the earlier resident solver over 82 arrays per precision
was 1.76e-15 in FP64 and 1.19e-6 in FP32. This included E, H, time
samples, snapshots and stored upper endpoints.

An undriven 16 × 16 × 24 PEC run with random positive octants sampled
the field norm every 100 steps for 60,000 steps. The largest ratio to
the initial norm was 1.13346 in FP32 and 1.13755 in FP64. This norm
differs from the conserved staggered energy. The result does not prove
stability for other materials.

## Reproduction

Use the same GPU and package versions for both sides of a comparison.
Set `PYTHONPATH` to the root of the checkout under test, and keep CUDA
temporary and cache directories on ASCII-only paths.

1. In the split checkout run `python /path/to/tile/benchmarks/operator_parity.py --save /path/to/reference.npz`.
2. In the tile checkout run `python -m benchmarks.operator_parity --compare /path/to/reference.npz --output differences.json`.
3. In each checkout run its own `python -m benchmarks.operator_timing --output timing.json`. The two versions use different low-level workspace arguments.
4. In the tile checkout run `python -m benchmarks.hodge --steps 60000 --output stability.json` for kernel resource usage and the long run.

No measurements on RTX 5080, multiple GPUs with NCCL, or general CNN
weights were available for this comparison.
