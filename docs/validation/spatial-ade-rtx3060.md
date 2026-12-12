# Spatial Lorentz timing on RTX 3060

The spatial ADE changes were tested at `fc1972e` against the earlier
resident integration at `3a4ff9b`. The [measurements](spatial-ade-rtx3060.json)
contain all seven samples per row and the peak allocated PyTorch bytes above
the pre-run baseline. Times below are medians in milliseconds per step.
These are FP32 measurements on one GeForce RTX 3060 with 12 GiB, driver
610.88, PyTorch 2.10.0+cu126 and CuPy 13.6.0. Each revision ran in a fresh
process with no competing compute workload.

## Uniform medium

The mesh has 96³ cells at 60 nm and 144 steps. The source is an electric
sheet, with a three-frequency observation. The instantaneous index is
1.5. The weighted case has two undamped poles of weight 0.2 with a
nonidentity spatial drive and current filter. The Yee project uses
corresponding local strengths. Its trapezoidal correction and the
post-injection spatial update have different time discretizations.

| Schedule | Material | Earlier | Shared ADE |
| --- | --- | ---: | ---: |
| Project | Yee dielectric | 0.25246 | 0.25239 |
| Project | Yee, two local poles, fused ADE | 0.81190 | 0.81235 |
| Project | Hodge, spatial weights, default | 20.49488 | 21.18426 |
| Project | Hodge, spatial weights, fused ADE | unavailable | 2.07786 |
| Staggered plane | Local dielectric | 0.38532 | 0.38629 |
| Staggered plane | Filtered dielectric | 0.56232 | 0.56424 |
| Staggered plane | Filtered spatial weights | 1.05747 | 1.05869 |

Selecting `fused_ade=True` reduces the project spatial-pole loop by 89.9%
relative to the earlier implementation. At this revision it still costs
2.56 times the local dispersive Yee loop. The goal of closing that gap
was not met. The default spatial-pole loop increased by 3.36%. The
preallocated staggered loop with weights changed by +0.11%.

## Lens-size mesh

The synthetic 234 × 234 × 110 case uses 384 steps, eight symmetric CPML
layers per side, alternating rings and a 10 µm aperture. It includes no
network inference or trained coefficients. These numbers pertain to the
field update at this mesh size.

| Staggered plane | Earlier | Shared ADE |
| --- | ---: | ---: |
| Local dielectric | 3.29057 | 3.29570 |
| Filtered dielectric and edge pairs | 6.39362 | 6.44638 |
| Filtered spatial weights and edge pairs | 8.42828 | 8.59963 |

## Reproduction

Use [the timing script at fc1972e](https://github.com/hyoseokp/TorchFDTD/blob/fc1972e/benchmarks/operator_timing.py)
for both revisions. Start a fresh process from the checkout under test,
set `PYTHONPATH` to its root and invoke the script by absolute path with
`--output results.json`. Add `--without-fused-weights` for `3a4ff9b`.
On Windows set `TEMP` and `TMP` to an ASCII-only scratch path and
`CUPY_CACHE_DIR` to an ASCII-only kernel cache.

Project timings use `result.summary["seconds"]` for the monitor-only
time loop with four-step CUDA graphs and one warm run. The staggered
schedule times one preallocated full-run graph with CUDA events after
checking replay against eager mode. Both omit initial material preparation.
Compare rows within one schedule. The reported peaks include live inputs
and setup allocations and exclude memory outside the PyTorch allocator.
The timings give no hardware DRAM counters or RTX 5080 results.
