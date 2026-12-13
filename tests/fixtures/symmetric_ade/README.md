# Shared ADE reference

The 22 arrays in `reference.npz` were produced on the CPU in separate
processes at both of these TorchFDTD commits.

* `209d9225bc32ae1c2b3e9791fa4af3c648ccaf59` used `HodgeSimulation.run`.
* `3a4ff9bdf55a796c626318fdab4f083a24611754` used `DifferentiableSimulation`.

All array bytes matched between the two runs. The archive SHA-256 is
`f183ece4d9003ab102442cbe6ef75078631e50bf2670461152ec15f9e70ef0be`.
The reference environment used Windows, Python 3.10.2, NumPy 2.2.6,
PyTorch 2.10.0+cu126 and one CPU thread.

The 4 × 3 × 12 symmetric CPML case has two frequencies, two lossless
poles, a nonidentity pole filter and spatially varying S, O and W.
`field` is the raw complex DFT after 37 steps. The other seven FP64
arrays are derivatives with respect to Sx, Sy, Sz, O, Wx, Wy and Wz
for the same fixed complex cotangent. The test compares each complete
array by relative L2 error. The 5 × 5 × 5 Yee case uses a sampled pulse
in a periodic cell with one Lorentz material and a second material with
Drude and Lorentz poles. Each precision contributes seven result arrays.

To verify the fixture, run the following Python from the root of **each**
reference checkout in a fresh process with that checkout first on
`PYTHONPATH`. Set `CUDA_VISIBLE_DEVICES=-1`, `OMP_NUM_THREADS=1`,
`MKL_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`. Point `test` to the
current test file, which defines the inputs, random seed and observation.

```python
from runpy import run_path
import numpy as np
import torchfdtd
import torchfdtd.hodge as hodge

test = run_path("/path/to/current/tests/test_shared_ade.py")
print(torchfdtd.__file__)
if hasattr(hodge, "HodgeSimulation"):
    def factory(grid, **kw):
        return hodge.HodgeSimulation(grid, **kw).run
else:
    factory = test["_hodge"]

arrays = test["_symmetric"](factory, "cpu")
for precision in ("float32", "float64"):
    values = test["_yee"](precision, "cpu", False)
    arrays.update({precision+"_"+k: v for k, v in values.items()})
with np.load(test["FIXTURE"], allow_pickle=False) as baseline:
    assert arrays.keys() == set(baseline.files)
    assert all(v.shape == baseline[k].shape and v.dtype == baseline[k].dtype and
               v.tobytes() == baseline[k].tobytes() for k, v in arrays.items())
    print(len(arrays), "byte-identical arrays")
```

The fixture was serialized with `np.savez_compressed("reference.npz", **arrays)`.
Compare array values using the tests on other systems. The compressed
file's checksum can depend on the compression library.
