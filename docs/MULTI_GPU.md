# One simulation on several GPUs

`Simulation(project, devices=4)` divides one run among four CUDA devices of the computer. It needs no launcher and no
process group: one Python process drives all devices.

```python
from torchfdtd import Simulation

result = Simulation(project, devices=4).run()                          # the first four devices
result = Simulation(project, devices=[0, 2]).run(monitors_only=True)   # chosen ones
```

On the command line it is `torchfdtd run project.json --devices 4`. Gradients take the same setting:

```python
from torchfdtd import DifferentiableSimulation, SpectralAdjointOptions

options = SpectralAdjointOptions(design_cells=(None, None, (40, 75)), devices=4)
planes = DifferentiableSimulation(project, options, observation="plane")(epsilon, frequency_hz)
```

`epsilon` and its gradient lie on one device, which need not be one of those of the run. The rest is as in
[SPECTRAL_ADJOINT.md](SPECTRAL_ADJOINT.md).

## Method

The grid is cut along x into one slab per device. The kernels are those that take several time steps per launch
([CUDA_MULTISTEP.md](CUDA_MULTISTEP.md)). For a launch of T steps a slab also holds T+1 planes of each neighbour. The launch
computes them too, and every step spoils one more of them from the outside inwards. After the launch the devices copy the
planes next to the cuts directly to each other: E, H and the CPML memory of the other two axes.

Point monitors, frequency planes and the checks for decay and divergence run on the slabs. A point of a frequency plane belongs
to the slab that holds all cells of its interpolation.

## Results

Every value that is kept comes from the same arithmetic in the same order as on one device. The tests compare both runs on two
to four GPUs: fields, frames, point traces, plane spectra and spectral gradients are equal bit for bit. There are three exceptions:

- With a Bloch phase along x the ghost planes beyond the seam are multiplied by the phase, and the results agree to rounding.
- The energy of the diagnostics is a sum over the slabs and agrees to rounding.
- The automatic `sample_every` of a spectral gradient depends on the steps per launch. Where one device takes other steps per launch
  than several, set `sample_every` to compare the two.

A saved run (`checkpoint=`) continues only on the same number of devices.

## Supported runs

Runs of `Simulation` on several devices need the kernels of several steps per launch: real or Bloch fields, uniform or graded
meshes in 2D and 3D, FP32 and FP64, CPML, periodic, Bloch and PEC faces, an absorber along one axis, dielectric materials, and
point, plane and one-way sources. The following are refused with the reason before anything is allocated:

- dispersive or tensor materials and subpixel interfaces
- PMC and symmetric faces, absorber faces on more than one axis, TFSF sources
- the CPU backend, the Torch kernels, `steps_per_launch=1`, streamed and tiled execution
- slabs that are too thin. With four steps per launch a slab keeps at least five planes, and at a CPML along x those of the layer too.

Gradients on several devices exist for `gradient="spectral"`. The recorded and checkpointed gradients divide a problem among
processes instead ([DISTRIBUTED.md](DISTRIBUTED.md)).

## Choosing the number of devices

Each cut costs about 2(T+1) planes that two devices compute twice, and a copy. The slabs should therefore be much thicker than
ten planes: make x the long axis where the choice is free. On small grids one device is faster.

The memory of the fields and materials divides by the number of devices. The limit of 2^31 cells
([EXECUTION_MODES.md](EXECUTION_MODES.md)) then applies to each slab. A region with `execution_mode="resident"` is checked for one
device when it is made, so leave the default `"auto"` for a larger grid. The permittivity is still sampled in host memory, and `monitors_only=True`
avoids the copy of all fields to the host.
