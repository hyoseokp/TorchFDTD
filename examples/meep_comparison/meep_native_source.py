"""Time a Meep device script of this folder with Meep's C++ Gaussian source in place of the shared Python pulse.

    MEEP_BACKEND=cuda-single python examples/meep_comparison/meep_native_source.py examples/meep_comparison/metalens/meep_metalens.py --part 3d --timing --out OUT

A Python source is evaluated on the CPU at every step. The monitors keep accumulating every step. For timing only: the
pulse differs from the one of the comparison.
"""
import functools
import runpy
import sys

import meep as mp

mp.CustomSource = lambda src_func, **options: mp.GaussianSource(.65, fwidth=.2)
for name in ('add_dft_fields', 'add_flux'):
    method = getattr(mp.Simulation, name)
    setattr(mp.Simulation, name, functools.partialmethod(lambda self, *args, _method, **options: _method(self, *args, decimation_factor=1, **options), _method=method))
sys.argv = sys.argv[1:]
sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0])
runpy.run_path(sys.argv[0], run_name='__main__')
