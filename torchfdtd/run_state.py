"""The state of an unfinished resident run: Simulation.run(checkpoint=...) saves it, and the same call continues from it."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

FORMAT = 'torchfdtd-run-state'


class RunState:
    """The state of an unfinished run in host memory: pass the same object to the next run(checkpoint=...).

    save() and load() move it to a file and back. A state belongs to one project and one version of TorchFDTD."""

    def __init__(self):
        self.data = None

    @property
    def steps(self):
        """Completed steps of the saved run, 0 without one."""
        return self.data['steps'] if self.data else 0

    def save(self, path):
        """Write the state to a file, which replaces an earlier one when it is complete."""
        if self.data is None:
            raise ValueError('This RunState holds no run yet.')
        path = Path(path)
        part = path.with_name(path.name+'.part')
        torch.save(self.data, part)
        os.replace(part, path)

    @classmethod
    def load(cls, path):
        state = cls()
        state.data = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(state.data, dict) or state.data.get('format') != FORMAT:
            raise ValueError(f'{path} is not a saved run.')
        return state

    def capture(self, arrays, settings, **values):
        """Copy the arrays of a run into host memory, that of the last capture where it fits.

        settings: what the run that continues must have in common with this one."""
        arrays = [torch.from_numpy(a) if isinstance(a, np.ndarray) else a for a in arrays]
        held = self.data['arrays'] if self.data else []
        if [(a.shape, a.dtype) for a in held] != [(a.shape, a.dtype) for a in arrays]:
            held = [torch.empty(a.shape, dtype=a.dtype) for a in arrays]
        self.data = None                                      # an interrupted copy is no state
        for a, b in zip(held, arrays):
            a.copy_(b)
        from .streamed_restart import runtime_sources
        self.data = dict(format=FORMAT, sources=runtime_sources(), settings=settings, arrays=held, **values)

    def check(self, settings):
        """Refuse a state of another project, version or kind of run. A setting 'auto' takes the saved one."""
        from .streamed_restart import runtime_sources
        if self.data['sources'] != runtime_sources():
            raise ValueError('Another version of TorchFDTD saved this run. Only the same version continues it.')
        for name, value in self.data['settings'].items():
            if settings[name] not in (value, 'auto'):
                raise ValueError(f'The saved run had {name}={value!r}, this one has {settings[name]!r}.')

    def restore(self, arrays):
        """Copy the state into the arrays of the run that continues."""
        for a, b in zip(self.data['arrays'], arrays, strict=True):
            b[...] = a.numpy() if isinstance(b, np.ndarray) else a
