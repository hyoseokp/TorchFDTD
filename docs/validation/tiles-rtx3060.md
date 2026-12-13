# Nonlocal CUDA tiles on RTX 3060

The tile implementation removed the propagation curl workspace. With
spatial pole weights, the staggered field loop used less memory but took
longer on this GPU. The resident project loop with the same pole model
became faster, both with and without the fused ADE option.

[Raw measurements and per-array differences](tiles-rtx3060.json) cover
`ca4dae5`. The [split-kernel baseline](spatial-ade-rtx3060.md) was
`fc1972e`. The subsequent baseline commit `2c7b9ea` added documentation
only. Both used a GeForce RTX 3060 with 12 GiB, driver 610.88, PyTorch
2.10.0+cu126 and CuPy 13.6.0. Each revision ran in a fresh process
without another compute workload.

## Step times

Each number is the median of seven FP32 timings in ms per step. The
preallocated plane experiment times CUDA graph replay, including the DFT.
The local row uses the Yee identity in the same staggered layout. The
filtered row adds the calibrated spatial operators, plus edge pairs for
the lens. The weighted row also advances two lossless spatial poles with
a nonidentity current filter. The lens has deterministic coefficients
at the target size. No model inference or trained weights enter the test.

| Plane schedule | 96³ bulk, 144 steps, split | Bulk, tile | 234 × 234 × 110 lens, 384 steps, split | Lens, tile |
| --- | ---: | ---: | ---: | ---: |
| Local Yee dielectric | 0.38629 | 0.37706 | 3.29570 | 3.59792 |
| Filtered dielectric | 0.56424 | 0.72721 | 6.44638 | 7.80958 |
| Filtered spatial weights | 1.05869 | 1.52304 | 8.59963 | 12.38698 |

The weighted plane loop took 43.9% longer on the bulk and 44.0% longer
on the lens. Its peak PyTorch allocation above baseline fell from
108,542,464 to 97,851,904 bytes on the bulk and from 1,050,174,976 to
989,916,672 bytes on the lens. Tiles recalculate overlapping halo values
and synchronize within each block. The measurements do not identify a
dominant bottleneck. Hardware DRAM counters were unavailable.

The current filter now checks the whole loaded halo during its existing
synchronization. It skips an all-zero component. Local diagonal operators
also avoid loading the halo. Compared with the [earlier tile measurements](https://github.com/hyoseokp/TorchFDTD/blob/462a13d/docs/validation/tiles-rtx3060.json)
these changes reduced the weighted step time by 12.3% on the bulk and
9.5% on the lens. The benefit depends on the distribution of the currents.

The resident project runs use a different observation layout and the
reported monitor-only loop time, with four-step graphs. Compare within a
row. A local project ADE uses its own trapezoidal update.

| Resident 96³ project | Split | Tile |
| --- | ---: | ---: |
| Yee dielectric | 0.25239 | 0.25213 |
| Yee local dispersion, fused ADE | 0.81235 | 0.81861 |
| Spatial weights, default | 21.18426 | 11.61634 |
| Spatial weights, fused ADE | 2.07786 | 1.92676 |

The default project loop with spatial weights took 45.2% less time.
With fused ADE the time decreased by 7.3%, though the weighted loop still
took 2.35 times as long as local Yee dispersion. With fused ADE, the peak
allocation for the weighted case fell from 140,466,688 to
129,849,856 bytes. These peak deltas include initial inputs and setup.
They do not measure the CUDA allocator's reserved pool.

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
| FP64 | 56 / 56 | 1.05657e-15 | 4.52051e-16 |
| FP32 | 48 / 48 | 6.06159e-7 | 2.25592e-7 |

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
