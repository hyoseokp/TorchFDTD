"""One boundary archive protocol for the Yee and Hodge frame layouts."""

import math

import pytest
import torch

from torchfdtd.reversible_trace import AsyncBoundaryTrace, TraceArchive, metadata, resolve_trace


HODGE = (11, 6, 2, 6, 3, 5)
YEE = (11, 2, 5, 3, 2)
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('dtype, size', [(torch.float32, 4), (torch.float64, 8)])
def test_hodge_transport_bytes(dtype, size):
    info = metadata(HODGE, 3, dtype)
    frame = size * math.prod(HODGE[1:])
    assert info['archive_bytes'] == HODGE[0] * frame
    assert info['pinned_staging_bytes'] == info['device_staging_bytes'] == 2 * 3 * frame
    assert info['host_reservation_bytes'] == (HODGE[0] + 2 * 3) * frame + 65536
    assert info['reusable_event_count'] == 8


@pytest.mark.parametrize('shape, dtype', [
    ((2, 5, 1, 6, 4, 4), torch.float32),
    ((2, 6, 1, 3, 4, 4), torch.float64),
    ((2, 6, True, 6, 4, 4), torch.float64),
    ((2, 6, 1, 6, 4, 0), torch.float64),
    ((2**63, 6, 1, 6, 4, 4), torch.float64),
    (HODGE, torch.complex64),
    (YEE, torch.float64),
])
def test_reject_invalid_layout_before_allocation(shape, dtype, monkeypatch):
    monkeypatch.setattr(torch, 'empty', lambda *a, **k: pytest.fail('unexpected allocation'))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: pytest.fail('unexpected device query'))
    with pytest.raises(ValueError):
        AsyncBoundaryTrace(shape, 'cuda', chunk_steps=1, dtype=dtype)
    with pytest.raises(ValueError):
        TraceArchive(shape, 'cuda', trace='auto', dtype=dtype)


def test_auto_uses_current_free_bytes_on_requested_device(monkeypatch):
    from torchfdtd import cuda_memory

    boundary = 5 * math.prod(HODGE) * 8 // 2
    free = iter((boundary, boundary + 1))
    calls = []

    def memory(device):
        calls.append(device)
        return next(free), 2**30

    monkeypatch.setattr(cuda_memory, 'cuda_mem_info', memory)
    for name in ('empty_cache', 'memory_reserved', 'memory_allocated'):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **k: pytest.fail('unexpected cache operation'))
    device = torch.device('cuda:3')
    for trace, result in [('device', 'device'), ('cpu', 'cpu'), ('auto', 'cpu'), ('auto', 'device')]:
        assert resolve_trace(HODGE, device, dtype=torch.float64, trace=trace) == result
    assert calls == [device, device]


@pytest.mark.parametrize('shape, dtype', [(HODGE, torch.float64), (YEE, torch.complex64)])
@pytest.mark.parametrize('trace', ['device', 'cpu', 'auto'])
def test_cpu_archive_and_saved_tensor_readers(shape, dtype, trace):
    samples = torch.arange(math.prod(shape)).reshape(shape).to(dtype)
    with TraceArchive(shape, 'cpu', trace=trace, dtype=dtype) as history:
        assert history.trace == ('cpu' if trace == 'auto' else trace)
        assert history.transport is None
        for n in range(shape[0]):
            frame = history.frame(n)
            assert frame.data_ptr() == history.archive[n].data_ptr()
            frame.copy_(samples[n])
            history.commit(n)
        history.finish()
        assert torch.equal(history.archive, samples)
        saved = history.archive
        for _ in range(2):
            with history.reverse() as frames:
                for n in reversed(range(shape[0])):
                    assert torch.equal(frames[n], samples[n])
                    assert frames[n].data_ptr() == saved[n].data_ptr()
    history.close()
    assert history.archive is None
    view = TraceArchive.from_saved(saved, 'cpu')
    with view.reverse() as frames:
        assert torch.equal(frames[0], samples[0])
    with pytest.raises(RuntimeError, match='ascending'):
        view.frame(0)


def test_direct_archive_order_cancellation_and_retry():
    with TraceArchive((1, *HODGE[1:]), 'cpu', dtype=torch.float64, trace='auto') as record:
        with pytest.raises(RuntimeError, match='ascending'):
            record.commit(0)
        record.frame(0).fill_(42)
        with pytest.raises(RuntimeError, match='incomplete'):
            record.finish()
        record.commit(0)
        record.finish()
        with pytest.raises(RuntimeError, match='cancelled'):
            with record.reverse() as frames:
                with pytest.raises(RuntimeError, match='active reverse'):
                    record.close()
                with pytest.raises(RuntimeError, match='local frame'):
                    frames[-1]
                raise RuntimeError('cancelled')
        with record.reverse() as frames:
            assert torch.all(frames[0] == 42)
    with pytest.raises(RuntimeError, match='complete trace'):
        with record.reverse():
            pytest.fail('read after close')


@pytest.mark.cuda
@CUDA
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('asynchronous', [False, True])
def test_cuda_host_staging_and_partial_final_chunk(dtype, asynchronous):
    device = torch.device('cuda', torch.cuda.current_device())
    samples = torch.arange(math.prod(HODGE), device=device, dtype=dtype).reshape(HODGE)
    with TraceArchive(HODGE, device, dtype=dtype, trace='cpu', chunk_steps=3, async_cpu=asynchronous) as record:
        assert (record.transport is not None) == asynchronous
        for n in range(HODGE[0]):
            record.frame(n).copy_(samples[n])
            record.commit(n)
        record.finish()
        assert torch.equal(record.archive, samples.cpu())
        # A saved tensor hook may have unpacked into a different host allocation.
        saved = record.archive.clone()
        view = TraceArchive.from_saved(saved, device, transport=record.transport)
        record.archive.zero_()
        recovered = torch.empty_like(samples)
        for _ in range(2):
            with view.reverse() as frames:
                for n in reversed(range(HODGE[0])):
                    frame = frames[n]
                    assert frame.device == device
                    recovered[n].copy_(frame)
            assert torch.equal(recovered, samples)


@pytest.mark.cuda
@CUDA
def test_device_archive_pointers_survive_graph_replay():
    samples = torch.zeros(HODGE, device='cuda', dtype=torch.float64)
    output = torch.empty_like(samples)
    graph = torch.cuda.CUDAGraph()
    with TraceArchive(HODGE, samples.device, dtype=samples.dtype, trace='device') as record:
        with torch.cuda.graph(graph):
            for n in range(HODGE[0]):
                record.frame(n).copy_(samples[n])
                record.commit(n)
            record.finish()
            with record.reverse() as frames:
                for n in reversed(range(HODGE[0])):
                    torch.add(frames[n], frames[n], out=output[n])
        for value in (3., 7.):
            samples.fill_(value)
            graph.replay()
            assert torch.equal(output, samples * 2)
