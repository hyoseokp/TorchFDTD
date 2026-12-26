"""Exact speedups of the reversible-CPML tile adjoint for the B200 build (FF_B200_KERNELS=1, hook in ff_opt.py).

torchfdtd_src stays byte-identical: every change below replaces a method or module attribute of the vendored torchfdtd in this
process only, like the FF_FAST patches in ff_opt.py. No approximation anywhere: each item is either bit-identical to the vendored
solver or (item 1) the same discrete adjoint evaluated on a smaller reconstruction interval (float32 round-off only).

1. FF_B200_INTERVAL=pil (default; =full keeps the solver's interval). The reversible adjoint reconstructs the primal E/H backwards
   in time on an inclusive z interval [a, b] and records, every step, E_x,y at b+1 and H_x,y at a-1. The solver takes the whole
   lossless interior (z 13..111 of 125); the reverse update inside [a, b] needs only those two halo planes, so any interval that
   covers the layers where epsilon can depend on the design gives the same gradient. ff_opt's eps_of (and loop_levelset10's) varies
   only on the pillar layers `pil`, so the interval becomes pil (35 layers). Sources and monitors outside the interval are carried
   by the recorded halos (forward) and by the full-domain adjoint (backward): the solver's own source check still runs against the
   full interior, and _undo_sources skips sources that do not touch [a, b] (their fields there are never read). The terminal copy,
   drift check and memory reservation follow the interval. Every call checks epsilon == fixed_epsilon on the dropped layers and
   falls back to the full interval (once-per-model message) if not, so the forward is always the vendored forward.
   The returned d/d(epsilon) is zero on the dropped layers; eps_of does not depend on the design there, so d/d(design) is unchanged.
   Accuracy (3060, vs the float64 gradient of the same discrete model, 5.2 um period, 1200 steps): checkpointed float32 2.885e-6,
   reversible full interval 2.888e-6, pil 2.892e-6 rel L2 (pil vs full 2.3e-7); vs the checkpointed float32 gradient at 6.4 um,
   1200 steps: full 2.08e-7, pil 2.11e-7. The reversal round-off stays trapped between the
   two exact halo planes, which shows only on tiny short runs (1.2-3.6 um period, 300 steps: pil 2-4x the full interval, <= 2e-5).
2. FF_B200_FUSE_EG=1 (default). The backward step ran the reverse E update ('e': E -= cn/eps curl H) before the full-domain adjoint
   and the material VJP ('g': grad += -cn e_bar.curl H / eps^2) after it; both compute curl H of the same reconstructed H. The adjoint
   step (material_gradient=False) reads neither primal E nor H, so 'e' moves after it and one kernel computes curl H once and does
   both updates with the same expressions (bit-identical).
3. FF_B200_HYGIENE=1 (default): reverse interior kernels with __restrict__/const pointers and 32-bit index math without modulo
   (when 3*cells < 2^31); __launch_bounds__ on these, the fused Yee kernels and the adjoint kernels; FF_B200_AUTOTUNE=1 (default)
   times block sizes 128/256/512/1024 once per kernel source on scratch outputs and keeps the fastest (a thread computes only its
   own cell, so the block size cannot change any result). FF_B200_BLOCK=<n> fixes the example's split and reconstruction block size. The adjoint E-transpose reads
   fl(cn/epsilon) from a table built once per backward by the same NVRTC division instead of dividing 12 times per cell (same bytes;
   B200's FP32 rate grew much less than its bandwidth). NVRTC runs with --fmad=false, so unchanged expression trees give
   bit-identical floats.
Phase 2 (default off). FF_B200_FUSED_EH=1 requests the solver's fused E+H forward for both recorded and no-grad
runs. FF_B200_FUSED_EH=naive forces the solver's gather layout. FF_B200_FUSED_ADJ=1 requests the native
one-pass field transpose. Both options are applied before memory admission and monitor binding.
FF_B200_VERBOSE=1 prints every autotune table. Complex (Bloch) fields, PMC faces, subpixel and dispersive grids keep the vendored code.
Phase 3 (2026-09-30, bit-identical, default off):
4. FF_FAST_OBS=1: the monitor tables of a solve are built once per observer tuple of a model and reused. _System.prepare_observations
   (every forward) and FusedAdjointCUDA.observer_kernel (every backward) loop in Python over each of the ~6e5 plane monitors:
   A100, E2 1040^2 tile: 1.42 s per forward and 2.70 s per backward, independent of the step count (the 2.8-3.3 s per unit
   that B200/H200 spent outside the adjoint kernels). The cached index tensors and observer layout are the arrays the first call
   built (read-only in every consumer), keyed by the identity of the model's observer tuple (held alive), shape and device.
5. FF_B200_ADJ_FAST=1: the split adj_Ht / adj_Et kernels get a branch-free path for cells with 1 <= x, y <= n-2 and z (and z-1) outside every z-CPML
   segment: the vendored per-term expressions in the vendored order (lo edge +=, hi edge -=), without the edge, CPML and seam
   tests that are all false there. Other cells take the unchanged vendored body. Same floats (--fmad=false, same expression
   trees); only the instruction count per cell drops (B200 ran these two kernels at 34-41 % of HBM bandwidth).
"""
from dataclasses import replace
import hashlib, math, os
import numpy as np
import torch
import torchfdtd.reversible_cpml as _rc
import torchfdtd.reversible_cuda_fused as _fused
from torchfdtd.boundaries import CURL_TERMS as _CURL
import torchfdtd.reversible_cpml_kernels as _rk
import torchfdtd.cuda_kernels as _ck
import torchfdtd.cuda_adjoint as _ca
from torchfdtd.cuda_bootstrap import prepare_cuda_kernels

CANDIDATES = (128, 256, 512, 1024)
CFG = {}
_ORIG = {}
_PIL = None                     # (first, last, nz) of the pillar layers
_TUNED = {}                     # sha1(kernel source) -> dict(label, bs, ms, count)
_KERNELS = {}                   # (source, device) -> (function, module); bypasses the 64-entry lru_cache of _compile
_WARNED = set()


def _env(name, default):
    return os.environ.get(name, default)


def _say(*a):
    if os.environ.get("FF_MULTI_RANK", "0") == "0" or os.environ.get("FF_MULTI_VERBOSE", "0") == "1":
        print("[b200_kernels]", *a, flush=True)


def configure(**kw):
    """Set options (interval 'pil'|'full', fuse_eg, hygiene, autotune, block, verbose); unspecified keys keep their value."""
    unknown = set(kw) - {"interval", "fuse_eg", "hygiene", "autotune", "block", "verbose", "fused_eh", "fused_adj", "fast_obs", "adj_fast"}
    if unknown: raise ValueError(f"unknown b200_kernels options {sorted(unknown)}")
    CFG.update(kw)
    if CFG["interval"] not in ("pil", "full"): raise ValueError("FF_B200_INTERVAL must be pil or full")
    if CFG["block"] is not None and CFG["block"] not in CANDIDATES: raise ValueError(f"FF_B200_BLOCK must be one of {CANDIDATES}")


def set_pil(pil):
    """Pillar layers (bool over z, one contiguous run) = the reconstruction interval of item 1."""
    global _PIL
    p = np.asarray(pil.detach().cpu() if isinstance(pil, torch.Tensor) else pil).astype(bool).ravel()
    idx = np.flatnonzero(p)
    if idx.size < 2 or not (np.diff(idx) == 1).all(): raise ValueError("pil must be one contiguous run of at least two z layers")
    _PIL = (int(idx[0]), int(idx[-1]), int(p.size))


def enable(g=None, **kw):
    """Install the patches (idempotent). g: the caller's globals (ff_opt.py / zonec_multi.py), which supply `pil`."""
    blk = _env("FF_B200_BLOCK", "")
    configure(interval=_env("FF_B200_INTERVAL", "pil"), fuse_eg=_env("FF_B200_FUSE_EG", "1") == "1",
              hygiene=_env("FF_B200_HYGIENE", "1") == "1", autotune=_env("FF_B200_AUTOTUNE", "1") == "1",
              block=int(blk) if blk else None, verbose=_env("FF_B200_VERBOSE", "0") == "1", fused_eh={"0": False, "naive": "naive"}.get(_env("FF_B200_FUSED_EH", "0"), "march"),
              fused_adj=_env("FF_B200_FUSED_ADJ", "0") == "1", fast_obs=_env("FF_FAST_OBS", "0") == "1", adj_fast=_env("FF_B200_ADJ_FAST", "0") == "1")
    configure(**kw)
    if CFG["fast_obs"]: _install_fast_obs()
    if g is not None and g.get("pil") is not None: set_pil(g["pil"])
    if CFG["interval"] == "pil" and _PIL is None: raise ValueError("FF_B200_INTERVAL=pil needs the pillar layers: enable(globals()) after `pil` is defined")
    if not _ORIG:
        _ORIG.update(snapshot=_rc._ReversibleCPMLSimulation._snapshot, run=_rc._ReversibleCPMLSimulation._run,
                     interior=_rk._InteriorCUDA, undo=_rk.InteriorReconstruction._undo_sources,
                     yee_init=_ck.FusedYeeCUDA.__init__, yee_update=_ck.FusedYeeCUDA.update,
                     adj_init=_ca.FusedAdjointCUDA.__init__, adj_step=_ca.FusedAdjointCUDA.step)
        _rc._ReversibleCPMLSimulation._snapshot = _snapshot
        _rc._ReversibleCPMLSimulation._run = _run
        _rk._InteriorCUDA = _Interior
        _rk.InteriorReconstruction._undo_sources = _undo_sources
        _ck.FusedYeeCUDA.__init__ = _yee_init; _ck.FusedYeeCUDA.update = _yee_update
        _ca.FusedAdjointCUDA.__init__ = _adj_init; _ca.FusedAdjointCUDA.step = _adj_step
        _ORIG["make_forward"] = _fused.make_forward
        _fused.make_forward = _make_forward
    _say(f"enabled: interval {CFG['interval']}{' z %d..%d' % _PIL[:2] if CFG['interval'] == 'pil' else ''}, fuse_eg {int(CFG['fuse_eg'])}, "
         f"hygiene {int(CFG['hygiene'])}, block {CFG['block'] or ('autotune' if CFG['autotune'] else 'default')}, fused_eh {CFG['fused_eh'] or 0}, fused_adj {int(CFG['fused_adj'])}"
         f", fast_obs {int(CFG['fast_obs'])}, adj_fast {int(CFG['adj_fast'])}")


def disable():
    """Restore the vendored methods (objects built while enabled keep their kernels)."""
    if not _ORIG: return
    _rc._ReversibleCPMLSimulation._snapshot = _ORIG["snapshot"]; _rc._ReversibleCPMLSimulation._run = _ORIG["run"]
    _rk._InteriorCUDA = _ORIG["interior"]; _rk.InteriorReconstruction._undo_sources = _ORIG["undo"]
    _ck.FusedYeeCUDA.__init__ = _ORIG["yee_init"]; _ck.FusedYeeCUDA.update = _ORIG["yee_update"]
    _ca.FusedAdjointCUDA.__init__ = _ORIG["adj_init"]; _ca.FusedAdjointCUDA.step = _ORIG["adj_step"]
    _fused.make_forward = _ORIG["make_forward"]
    _ORIG.clear()


def solver_options(options):
    """Select native kernels before the solver plans storage and binds both field banks."""
    if not _ORIG:
        return options
    if not (CFG["fused_eh"] or CFG["fused_adj"]):
        return options
    block = options.block_size
    if block is None:
        block = CFG["block"] or ("auto" if CFG["autotune"] else None)
    return replace(options, block_size=block,
                   forward_kernel="fused_eh" if CFG["fused_eh"] else options.forward_kernel,
                   adjoint_kernel="one_pass" if CFG["fused_adj"] else options.adjoint_kernel)


def _make_forward(system, requested, report):
    """The historical naive flag explicitly requests the solver's gather layout."""
    if CFG["fused_eh"] != "naive" or _fused.forward_eligibility_reason(system):
        return _ORIG["make_forward"](system, requested, report)
    try:
        engine = _fused.FusedEHGather(system, requested, report)
    except RuntimeError as error:
        if "compilation failed" not in str(error):
            raise
        report["fallback_reason"]["forward"] = str(error)
        return None
    report.update(forward_kernel_used="fused_eh", forward_kernel_variant="gather")
    return engine


def tune_report():
    """Autotune decisions so far: list of dict(label, bs, ms={bs: fastest ms}, count)."""
    return [dict(v) for v in _TUNED.values()]


# ---------------- 1. reconstruction interval = pillar layers ----------------
def _restricted(self, project, full):
    if CFG.get("interval") != "pil" or _PIL is None or getattr(self, "_b200_full", False): return full
    lo, hi, nz = _PIL
    if project.region.shape[2] != nz or not full[0] <= lo < hi <= full[1]: return full
    return (lo, hi)


def _snapshot(self):
    project, full = _ORIG["snapshot"](self)                 # vendored validation, sources checked against the full interior
    return project, _restricted(self, project, full)


def _run(self, epsilon, spectral, *, fixed_epsilon):
    """Run the solver on the full interval when epsilon differs from fixed_epsilon
    on a layer the restricted interval would take from fixed_epsilon."""
    if CFG.get("interval") == "pil" and _PIL is not None and isinstance(epsilon, torch.Tensor) and isinstance(fixed_epsilon, torch.Tensor) \
            and epsilon.shape == fixed_epsilon.shape and epsilon.device == fixed_epsilon.device and epsilon.dim() >= 3:
        project, full = _ORIG["snapshot"](self)
        a, b = _restricted(self, project, full)
        if (a, b) != full:
            with torch.no_grad():
                same = torch.equal(epsilon[:, :, full[0]:a], fixed_epsilon[:, :, full[0]:a]) and \
                       torch.equal(epsilon[:, :, b + 1:full[1] + 1], fixed_epsilon[:, :, b + 1:full[1] + 1])
            if not same:
                if id(self) not in _WARNED:
                    _WARNED.add(id(self)); _say(f"epsilon differs from fixed_epsilon outside z {a}..{b}: this model uses the full interval {full}")
                self._b200_full = True
                try: return _ORIG["run"](self, epsilon, spectral, fixed_epsilon=fixed_epsilon)
                finally: self._b200_full = False
    return _ORIG["run"](self, epsilon, spectral, fixed_epsilon=fixed_epsilon)


def _undo_sources(self, family, field, n):
    """Vendored undo, minus sources whose z extent misses [a, b]: their cells are poisoned exterior or a halo plane that is
    overwritten from the trace before its next read, so subtracting there is never observed."""
    nz = self.system.region.shape[2]
    for loc, component, wave, profile in reversed(self.system.sources[family]):
        z = loc[2]
        lo, hi = (z.indices(nz)[0], z.indices(nz)[1] - 1) if isinstance(z, slice) else (z, z)
        if hi < self.a or lo > self.b: continue
        field[loc + (component,)] -= wave[n] if profile is None else wave[n] * profile


# ---------------- compile, bind, autotune ----------------
def _compiled(source, device, name):
    import cupy
    key = (source, device)
    if key not in _KERNELS:
        with cupy.cuda.Device(device):
            _KERNELS[key] = _ck._compile.__wrapped__(source, device, cupy.cuda.Device(device).compute_capability, name)
    return _KERNELS[key]


def _bounded(source, name, bs):
    head = f'extern "C" __global__ void {name}('
    assert source.count(head) == 1, f"kernel head {head!r} not found once"
    return source.replace(head, f'extern "C" __global__ void __launch_bounds__({bs}) {name}(')


def _written(source, name):
    """Per parameter: True when the kernel may write it (declared without const)."""
    params = source[source.index(f"{name}(") + len(name) + 1: source.index(")", source.index(f"{name}("))].split(",")
    return [not p.strip().startswith("const") for p in params]


def _best_ms(fn, grid, block, args, device, warm=2, reps=7):
    """Fastest of `reps` timed launches (the minimum is the robust statistic when the GPU is shared)."""
    import cupy
    stream = torch.cuda.current_stream(device)
    with cupy.cuda.Device(device), cupy.cuda.ExternalStream(stream.cuda_stream, device_id=device):
        for _ in range(warm): fn(grid, block, args)
        out = []
        for _ in range(reps):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(stream); fn(grid, block, args); e.record(stream); e.synchronize(); out.append(s.elapsed_time(e))
    return min(out)


def _select(label, source, name, tensors, arrays, count, device, default):
    """(function, module, block size) for this kernel source; autotuned once per source on scratch copies of the written arguments."""
    import cupy
    if CFG["block"]: bs = CFG["block"]
    elif not CFG["autotune"]: bs = default
    else:
        key = hashlib.sha1(f"{device}|{count}|{source}".encode()).hexdigest()
        if key not in _TUNED:
            scratch = [torch.zeros_like(t) if w else None for t, w in zip(tensors, _written(source, name))]
            args = tuple(_ck._direct_cuda_view(cupy, s) if s is not None else a for s, a in zip(scratch, arrays))
            fns = {b: _compiled(_bounded(source, name, b), device, name)[0] for b in CANDIDATES}
            ms = {b: math.inf for b in CANDIDATES}
            for _ in range(2):                                      # two interleaved sweeps
                for b in CANDIDATES: ms[b] = min(ms[b], _best_ms(fns[b], ((count + b - 1) // b,), (b,), args, device))
            del args, scratch
            best = min(ms, key=ms.get)
            _TUNED[key] = dict(label=label, bs=best, ms=ms, count=count)
            msg = f"autotune {label}: block {best} ({ms[best]:.3f} ms; " + ", ".join(f"{b}:{t:.3f}" for b, t in ms.items()) + ")"
            if CFG["verbose"] or len(_TUNED) <= 12: _say(msg)
        bs = _TUNED[key]["bs"]
    fn, module = _compiled(_bounded(source, name, bs), device, name)
    return fn, module, bs


# ---------------- 2+3. reverse interior kernels ----------------
class _Interior:
    """Real-field reconstruction. The solver calls run('h') then run('eg').
    The latter reverses E and adds its material VJP with one curl H when
    fusion is enabled, or with the two original kernels otherwise."""

    def __init__(self, s, a, b, gradient, eb, *, block_size=None, legacy=False, report=None):
        self.s = s; self.cp = prepare_cuda_kernels(); self.a = a; self.b = b
        nx, ny, nz = s.region.shape; cn = s.grid.courant_number
        diagonal = s.epsilon.ndim == 4
        depth = b - a + 1; self.count = nx * ny * depth
        hyg = CFG["hygiene"] and not legacy
        self.fuse = CFG["fuse_eg"]
        if hyg and 3 * nx * ny * nz < 2 ** 31:
            common = f'''const int q=blockIdx.x*blockDim.x+threadIdx.x;
 if(q>={self.count})return;
 const int r=q/{depth};const int z=q-r*{depth}+{a};const int y=r%{ny};const int x=r/{ny};
 const int i=(x*{ny}+y)*{nz}+z;
 const int xp=x=={nx - 1}?i-{(nx - 1) * ny * nz}:i+{ny * nz};
 const int xm=x==0?i+{(nx - 1) * ny * nz}:i-{ny * nz};
 const int yp=y=={ny - 1}?i-{(ny - 1) * nz}:i+{nz};
 const int ym=y==0?i+{(ny - 1) * nz}:i-{nz};
 '''
        else:                                                       # the vendored index math
            common = f'''const long long q=(long long)blockIdx.x*blockDim.x+threadIdx.x;
 const long long depth={b - a + 1};if(q>={nx * ny * (b - a + 1)})return;
 const long long z=q%depth+{a},y=(q/depth)%{ny},x=q/(depth*{ny});
 const long long i=(x*{ny}+y)*{nz}+z;
 const long long xp=(((x+1)%{nx})*{ny}+y)*{nz}+z;
 const long long xm=(((x+{nx}-1)%{nx})*{ny}+y)*{nz}+z;
 const long long yp=(x*{ny}+(y+1)%{ny})*{nz}+z;
 const long long ym=(x*{ny}+(y+{ny}-1)%{ny})*{nz}+z;
 '''
        def curl(forward):
            diffs = {}
            for axis, plus, minus in [('x', 'xp', 'xm'), ('y', 'yp', 'ym'), ('z', 'i+1', 'i-1')]:
                for c in range(3):
                    diffs[axis, c] = f'(f[3*({plus})+{c}]-f[3*i+{c}])' if forward else f'(f[3*i+{c}]-f[3*({minus})+{c}])'
            curls = [diffs['y', 2] + '-' + diffs['z', 1], diffs['z', 0] + '-' + diffs['x', 2], diffs['x', 1] + '-' + diffs['y', 0]]
            return ''.join(f'const float c{c}={v};\n' for c, v in enumerate(curls))
        def update(forward, out='out'):
            body = ''
            for c in range(3):
                ep = f'eps[3*i+{c}]' if diagonal else 'eps[i]'
                scale = f'((float){cn:.17g})' if forward else f'(-((float){cn:.17g})/{ep})'
                body += f'{out}[3*i+{c}]+={scale}*c{c};'
            return body
        def vjp(out='out'):
            if diagonal:
                return ''.join(f'{out}[3*i+{c}]+=(-((float){cn:.17g})*bar[3*i+{c}]*c{c})/(eps[3*i+{c}]*eps[3*i+{c}]);' for c in range(3))
            return f'{out}[i]+=(-((float){cn:.17g})*((bar[3*i]*c0+bar[3*i+1]*c1)+bar[3*i+2]*c2))/(eps[i]*eps[i]);'
        R = ' __restrict__' if hyg else ''                        # hygiene off: the vendored head and index math exactly
        head = f'extern "C" __global__ void interior(const float*{R} f,float*{R} out,const float*{R} eps,const float*{R} bar'
        E, H = s.grid.E, s.grid.H
        plan = {'h': (common + '\n' + curl(True) + update(True), (E, H, s.epsilon, eb)),
                'e': (common + '\n' + curl(False) + update(False), (H, E, s.epsilon, eb)),
                'g': (common + '\n' + curl(False) + vjp(), (H, gradient, s.epsilon, eb))}
        if self.fuse:
            plan = {'h': plan['h'], 'eg': (common + '\n' + curl(False) + update(False) + vjp('grad'), (H, E, s.epsilon, eb, gradient))}
        self.kernels = {}
        dev = s.device.index
        with self.cp.cuda.Device(dev), self.cp.cuda.ExternalStream(torch.cuda.current_stream(s.device).cuda_stream, device_id=dev):
            for name, (body, tensors) in plan.items():
                source = head + (f',float*{R} grad' if name == 'eg' else '') + '){' + body + '}'
                arrays = tuple(_ck._direct_cuda_view(self.cp, t) for t in tensors)
                if block_size is not None:
                    from torchfdtd.reversible_cuda_tuning import select_launch
                    fn, module, bs = select_launch(source, "interior", tensors, arrays, self.count, dev,
                                                   block_size, default=128, label=f"interior_{name}", report=report)
                elif hyg:
                    fn, module, bs = _select(f"rev_{name}", source, 'interior', tensors, arrays, self.count, dev, 128)
                else:
                    fn, module = _compiled(source, dev, 'interior'); bs = 128
                self.kernels[name] = (fn, arrays, module, bs)
        # InteriorReconstruction sets bar to the current electric cotangent
        # after the native one-pass adjoint swaps its two parity buffers.
        self.bar = self.initial_bar = eb
        self.bar_variants = {}

    def run(self, name):
        if name == 'eg' and not self.fuse:
            self.run('e')
            self.run('g')
            return
        fn, arrays, _, bs = self.kernels[name]
        if name in ("eg", "g") and self.bar is not self.initial_bar:
            key = (name, self.bar.data_ptr())
            if key not in self.bar_variants:
                self.bar_variants[key] = arrays[:3] + (_ck._direct_cuda_view(self.cp, self.bar),) + arrays[4:]
            arrays = self.bar_variants[key]
        dev = self.s.device.index
        with self.cp.cuda.Device(dev), self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.s.device).cuda_stream, device_id=dev):
            fn(((self.count + bs - 1) // bs,), (bs,), arrays)


# ---------------- 3. fused Yee and adjoint kernels: launch bounds + block size ----------------
def _yee_init(self, grid, *, direct_views=False, bindings_cache=None,
              cells_per_thread=1, block_size=None, report=None, deferred=False):
    _ORIG["yee_init"](self, grid, direct_views=direct_views, bindings_cache=bindings_cache,
                      cells_per_thread=cells_per_thread, block_size=block_size, report=report, deferred=deferred)
    if (deferred or type(self) is not _ck.FusedYeeCUDA or grid.E.dtype != torch.float32 or not CFG.get("hygiene")
            or cells_per_thread != 1 or block_size is not None or bindings_cache is not None
            or self.interface_update is not None or grid.material_states
            or getattr(grid, 'pmc_lower', None) or getattr(grid, 'pmc_upper', None)):
        return
    tuned = {}
    for forward in (False, True):
        _, arrays, _ = self.launches[forward]
        source, tensors = self._source(forward)
        count = self.launch_count(grid, forward)
        fn, module, bs = _select("yee_" + ("H" if forward else "E"), source, 'yee_update', tensors, arrays, count, self.device, 256)
        tuned[forward] = (fn, arrays, module, count, bs)
    self._b200 = tuned


def _yee_update(self, forward):
    tuned = getattr(self, "_b200", None)
    if tuned is None: return _ORIG["yee_update"](self, forward)
    fn, arrays, _, count, bs = tuned[forward]
    with self.cp.cuda.Device(self.device), self._stream():
        fn(((count + bs - 1) // bs,), (bs,), arrays)


def _adj_init(self, system, gradient, signal_bar, *, direct_views=False, buffers=None, material_gradient=True, electric_seed=None, curl_permittivity=None):
    _ORIG["adj_init"](self, system, gradient, signal_bar, direct_views=direct_views, buffers=buffers, material_gradient=material_gradient,
                      electric_seed=electric_seed, curl_permittivity=curl_permittivity)
    if (type(self) is not _ca.FusedAdjointCUDA or system.field_dtype != torch.float32
            or CFG["fused_adj"] or not CFG.get("hygiene") or buffers is not None
            or system.decomposition is not None or system.pmc):
        return
    tuned = {}
    cn = f'((float)({self.system.grid.courant_number:.17g}))'
    with self.cp.cuda.Device(self.device), self.stream():
        for (forward, phase), (_, arrays, _) in self.launches.items():
            code, tensors = self.source(forward, phase)
            if CFG.get("adj_fast") and not self.material_gradient: code = _adj_fast(self, code, forward, cn)
            if not forward and not self.material_gradient and f'{cn}/epsilon[' in code and 'epsilon[' not in code.replace(f'{cn}/epsilon[', ''):
                # every epsilon read of the E-transpose is the scale cn/epsilon[j]: read fl(cn/epsilon) from a table computed once by
                # the same NVRTC division (correctly rounded both ways), in the epsilon slot -> same bytes, no per-term division
                if getattr(self, "_b200_scale", None) is None: self._b200_scale = _scale_table(self.epsilon, cn, self.device)
                code = code.replace(f'{cn}/epsilon[', 'epsilon[')
                k = next(n for n, t in enumerate(tensors) if t is self.epsilon)
                tensors = list(tensors); tensors[k] = self._b200_scale
                arrays = tuple(_ck._direct_cuda_view(self.cp, self._b200_scale) if n == k else a for n, a in enumerate(arrays))
            fn, module, bs = _select("adj_" + ("Ht" if forward else "Et"), code, 'adjoint_update', tensors, arrays, self.count, self.device, 256)
            tuned[forward, phase] = (fn, arrays, module, bs)
    self._b200 = tuned


def _adj_fast(adj, code, forward, cn):
    """Item 5: the vendored adjoint_update source with a branch-free block for the interior cells inserted after `r0=r1=r2=0`.
    Returns `code` unchanged when the grid has anything the block does not reproduce (metric, PEC wall, non-periodic x/y, x/y CPML)."""
    s = adj.system; g = s.grid; nx, ny, nz = s.region.shape; strides = (ny * nz, nz, 1)
    anchor = 'float r0=0,r1=0,r2=0;'
    if (g.E.dtype != torch.float32 or g.metric or getattr(g, "pec_upper", {}) or dict(g.wrap) != {0: 1.0, 1: 1.0} or min(nx, ny, nz) < 3
            or code.count(anchor) != 1 or any(idx for (fw, axis, _), idx in s.keys.items() if axis != 2)):
        return code
    bad = set()
    for (fw, axis, _), idx in s.keys.items():
        if fw == forward and axis == 2:
            for k in idx: sl = s.segments[k]['slice'][2]; bad.update(range(sl.start, sl.stop))
    ok = [z for z in range(1, nz - 1) if z not in bad and z - 1 not in bad]
    if not ok: return code
    zlo, zhi = ok[0], ok[-1]
    if ok != list(range(zlo, zhi + 1)): return code                         # the free z range must be one run
    diagonal = adj.epsilon.shape[-1] == 3
    def eps(index, component):
        return 'epsilon[0]' if adj.epsilon.numel() == 1 else f'epsilon[{"3*(" + index + ")+" + str(component) if diagonal else index}]'
    L = [f'if(x>=1 && x<={nx - 2} && y>=1 && y<={ny - 2} && z>={zlo} && z<={zhi}){{']
    for axis, comp, out, sign in _CURL:                                     # vendored order: per term the lo edge (+=), then the hi edge (-=)
        stride = strides[axis]
        for index, op in ((f'i-{stride}', '+='), ('i', '-=')):
            target = index if forward else f'({index})+{stride}'
            scale = f'-{cn}' if forward else f'{cn}/{eps(target, out)}'
            L.append(f'{{float d=({"-" if sign < 0 else ""}(({scale})*bar[3*({target})+{out}]));r{comp}{op}d;}}')
    L += [f'target[3*i+{c}]+=r{c};' for c in range(3)] + ['return;', '}']
    return code.replace(anchor, anchor + '\n' + '\n'.join(L), 1)


# ---------------- item 4 (FF_FAST_OBS=1): monitor tables once per observer tuple ----------------
_OBS = {}                                                                   # key -> (observer tuple kept alive, cached tables)


def _obs_key(system, kind):
    src = getattr(system, "_fa_obs_src", None)
    g = system.grid
    if (system.field_dtype != torch.float32 or not isinstance(src, tuple) or len(system.monitors) != len(src)
            or any(g.pmc_blocks.get(f) for f in ("E", "H"))):
        return None
    return (kind, id(src), tuple(system.region.shape), str(system.device))


def _install_fast_obs():
    import torchfdtd.differentiable as _df
    if "sys_init" in _ORIG_OBS: return
    _ORIG_OBS.update(sys_init=_df._System.__init__, prep=_df._System.prepare_observations, obsk=_ca.FusedAdjointCUDA.observer_kernel)

    def sys_init(self, project, epsilon, *a, observation_monitors=None, **k):
        self._fa_obs_src = observation_monitors if isinstance(observation_monitors, tuple) else None
        return _ORIG_OBS["sys_init"](self, project, epsilon, *a, observation_monitors=observation_monitors, **k)

    def prep(self):
        key = _obs_key(self, "prep")
        if key is None: return _ORIG_OBS["prep"](self)
        hit = _OBS.get(key)
        if hit is None:
            _ORIG_OBS["prep"](self)
            _OBS[key] = (self._fa_obs_src, (list(self.observation_maps), list(self.face_observation_maps)))
            return
        self.observation_maps, self.face_observation_maps = list(hit[1][0]), list(hit[1][1])

    def obsk(self):
        key = _obs_key(self.system, "observer") if self.buffers is None and self.direct_views else None
        if key is None: return _ORIG_OBS["obsk"](self)
        hit = _OBS.get(key)
        if hit is None:
            out = _ORIG_OBS["obsk"](self)
            if out is not None: _OBS[key] = (self.system._fa_obs_src, (out[0], out[2], out[3], out[1][-1], self.observer_layout))
            return out
        fn, module, count, nmon, layout = hit[1]
        self.observer_layout = layout
        arrays = tuple(self.view(t) for t in (self.e_bar, self.h_bar, self.signal_bar)) + (self.view(layout),)
        return fn, (*arrays, np.int32(count), nmon), module, count

    _df._System.__init__ = sys_init; _df._System.prepare_observations = prep; _ca.FusedAdjointCUDA.observer_kernel = obsk


_ORIG_OBS = {}


def _scale_table(epsilon, cn, device):
    """fl(cn / epsilon) elementwise, compiled with the solver's NVRTC options (IEEE division, no FMA, no FTZ)."""
    import cupy
    out = torch.empty_like(epsilon)
    n = epsilon.numel()
    fn, _ = _compiled('extern "C" __global__ void scale_table(const float* __restrict__ e, float* __restrict__ s, const long long n) {'
                      f'const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) s[i] = {cn}/e[i];' '}', device, 'scale_table')
    with cupy.cuda.Device(device), cupy.cuda.ExternalStream(torch.cuda.current_stream(epsilon.device).cuda_stream, device_id=device):
        fn(((n + 255) // 256,), (256,), (_ck._direct_cuda_view(cupy, epsilon), _ck._direct_cuda_view(cupy, out), np.int64(n)))
    return out


def _adj_step(self, index, *, observation_index=None):
    tuned = getattr(self, "_b200", None)
    if tuned is None or getattr(self, "one_pass", None) is not None:
        return _ORIG["adj_step"](self, index, observation_index=observation_index)
    with self.cp.cuda.Device(self.device), self.stream():
        if self.observer is not None:
            fn, arrays, _, count = self.observer
            fn(((count + 127) // 128,), (128,), (*arrays, np.int32(index if observation_index is None else observation_index)))
        for forward in (True, False):
            fn, arrays, _, bs = tuned[forward, self.phase]
            fn(((self.count + bs - 1) // bs,), (bs,), arrays)
    self.phase = 1 - self.phase
