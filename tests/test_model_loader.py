"""Unit tests for ModelLoader lifecycle, CUDA guard, singleton, and unload."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from core.model_loader import (
    CudaUnavailableError,
    ModelLoader,
    ModelLoaderError,
    ModelOOMError,
    ModelState,
)


class _FakeCuda:
    def __init__(self, available: bool = True) -> None:
        self._available = available
        self.allocated_bytes = 0
        self.peak_bytes = 0
        self.empty_cache_calls = 0

    def is_available(self) -> bool:
        return self._available

    def get_device_name(self, idx: int = 0) -> str:
        _ = idx
        return "NVIDIA GeForce RTX 3050 6GB Laptop GPU"

    def mem_get_info(self, idx: int = 0) -> tuple[int, int]:
        _ = idx
        total = 6144 * 1024 * 1024
        return (total - self.allocated_bytes, total)

    def memory_allocated(self) -> int:
        return self.allocated_bytes

    def memory_reserved(self) -> int:
        return self.allocated_bytes

    def max_memory_allocated(self) -> int:
        return self.peak_bytes

    def reset_peak_memory_stats(self) -> None:
        self.peak_bytes = self.allocated_bytes

    def is_bf16_supported(self) -> bool:
        return True

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1
        self.allocated_bytes = 0

    def ipc_collect(self) -> None:
        pass


class _FakeTorch:
    __version__ = "2.11.0+cu128"
    float16 = "float16"
    bfloat16 = "bfloat16"
    float32 = "float32"

    class version:
        cuda = "12.8"

    def __init__(self, cuda_available: bool = True) -> None:
        self.cuda = _FakeCuda(available=cuda_available)


class _FakeModel:
    def __init__(self, fake_torch: _FakeTorch) -> None:
        self._torch = fake_torch
        self.device = "cpu"
        self.eval_called = False

    def to(self, device: str) -> "_FakeModel":
        self.device = device
        self._torch.cuda.allocated_bytes = 1200 * 1024 * 1024
        self._torch.cuda.peak_bytes = 1250 * 1024 * 1024
        return self

    def eval(self) -> "_FakeModel":
        self.eval_called = True
        return self


def test_cuda_unavailable_raises_without_cpu_fallback(tmp_path: Path) -> None:
    fake_torch = _FakeTorch(cuda_available=False)
    loader = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=fake_torch,
    )
    assert loader.state == ModelState.UNLOADED
    with pytest.raises(CudaUnavailableError):
        loader.load()
    assert loader.state == ModelState.ERROR
    assert loader.is_loaded is False


def test_lazy_load_singleton_and_concurrent_dedup(tmp_path: Path) -> None:
    fake_torch = _FakeTorch(cuda_available=True)
    call_counter = {"tok": 0, "model": 0}

    def fake_tok_loader(*args: Any, **kwargs: Any) -> dict[str, Any]:
        _ = (args, kwargs)
        call_counter["tok"] += 1
        time.sleep(0.04)
        return {"tokenizer": True}

    def fake_model_loader(*args: Any, **kwargs: Any) -> _FakeModel:
        _ = (args, kwargs)
        call_counter["model"] += 1
        time.sleep(0.04)
        return _FakeModel(fake_torch)

    loader = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=fake_torch,
        tokenizer_loader=fake_tok_loader,
        model_loader_fn=fake_model_loader,
    )
    assert loader.is_loaded is False
    assert loader.load_count == 0

    results: list[tuple[Any, Any]] = []
    threads = [
        threading.Thread(target=lambda: results.append(loader.load()))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == 4
    assert call_counter == {"tok": 1, "model": 1}
    assert loader.load_count == 1
    assert loader.is_loaded is True
    assert loader.state == ModelState.READY
    assert loader.last_load_metrics is not None
    assert loader.last_load_metrics.after.vram_allocated_mb == 1200.0
    # All concurrent callers receive the exact same model object
    first_model = results[0][0]
    assert all(m is first_model for m, _ in results)


def test_load_oom_and_generic_failure_handling(tmp_path: Path) -> None:
    fake_torch = _FakeTorch(cuda_available=True)

    def raise_oom(*args: Any, **kwargs: Any) -> Any:
        _ = (args, kwargs)
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    loader_oom = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf1"),
        torch_module=fake_torch,
        tokenizer_loader=lambda *a, **k: {},
        model_loader_fn=raise_oom,
    )
    with pytest.raises(ModelOOMError):
        loader_oom.load()
    assert loader_oom.state == ModelState.ERROR
    assert fake_torch.cuda.empty_cache_calls >= 1

    def raise_generic(*args: Any, **kwargs: Any) -> Any:
        _ = (args, kwargs)
        raise ValueError("Corrupted safetensors shard")

    loader_err = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf2"),
        torch_module=fake_torch,
        tokenizer_loader=lambda *a, **k: {},
        model_loader_fn=raise_generic,
    )
    with pytest.raises(ModelLoaderError):
        loader_err.load()
    assert loader_err.state == ModelState.ERROR


def test_unload_releases_resources_and_allows_reload(tmp_path: Path) -> None:
    fake_torch = _FakeTorch(cuda_available=True)
    loader = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=fake_torch,
        tokenizer_loader=lambda *a, **k: {"tok": 1},
        model_loader_fn=lambda *a, **k: _FakeModel(fake_torch),
    )

    loader.load()
    assert loader.is_loaded is True
    assert fake_torch.cuda.allocated_bytes > 0

    snap = loader.unload()
    assert loader.is_loaded is False
    assert loader.state == ModelState.UNLOADED
    assert snap.vram_allocated_mb == 0.0
    assert fake_torch.cuda.empty_cache_calls >= 1

    # Can cleanly reload later
    loader.load()
    assert loader.is_loaded is True
    assert loader.load_count == 2
