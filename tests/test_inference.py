"""Unit tests for InferenceEngine safety interception, generation, and OOM handling."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from core.inference import InferenceEngine, InferenceOOMError
from core.model_loader import ModelLoader
from core.safety import RiskLevel, SafetyAction


class _FakeTensor:
    def __init__(self, tokens: list[int]) -> None:
        self._tokens = tokens
        self.shape = (1, len(tokens))

    def to(self, device: str) -> "_FakeTensor":
        _ = device
        return self

    def __getitem__(self, idx: int) -> list[int]:
        assert idx == 0
        return self._tokens


class _FakeCuda:
    def is_available(self) -> bool:
        return True

    def get_device_name(self, idx: int = 0) -> str:
        _ = idx
        return "RTX 3050 6GB"

    def mem_get_info(self, idx: int = 0) -> tuple[int, int]:
        _ = idx
        return (4500 * 1024 * 1024, 6144 * 1024 * 1024)

    def memory_allocated(self) -> int:
        return 1300 * 1024 * 1024

    def memory_reserved(self) -> int:
        return 1400 * 1024 * 1024

    def max_memory_allocated(self) -> int:
        return 1450 * 1024 * 1024

    def reset_peak_memory_stats(self) -> None:
        pass

    def is_bf16_supported(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass

    def empty_cache(self) -> None:
        pass


class _FakeTorch:
    __version__ = "2.11.0+cu128"
    float16 = "float16"

    class version:
        cuda = "12.8"

    def __init__(self) -> None:
        self.cuda = _FakeCuda()

    def inference_mode(self) -> Any:
        return nullcontext()


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self, reply_text: str) -> None:
        self._reply_text = reply_text

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ) -> str:
        _ = (tokenize, add_generation_prompt, enable_thinking)
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return list(range(max(1, len(text.split()))))

    def __call__(
        self,
        text: str,
        return_tensors: str = "pt",
        add_special_tokens: bool = False,
    ) -> dict[str, Any]:
        _ = (return_tensors, add_special_tokens)
        ids = self.encode(text)
        return {"input_ids": _FakeTensor(ids)}

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = (token_ids, skip_special_tokens)
        return self._reply_text


class _FakeModel:
    def __init__(self, raise_oom: bool = False) -> None:
        self._raise_oom = raise_oom

    def to(self, device: str) -> "_FakeModel":
        _ = device
        return self

    def eval(self) -> "_FakeModel":
        return self

    def generate(self, **kwargs: Any) -> _FakeTensor:
        if self._raise_oom:
            raise RuntimeError("CUDA out of memory during generate")
        prompt_ids = kwargs["input_ids"][0]
        return _FakeTensor(prompt_ids + [101, 102, 103, 104])


def test_crisis_prompt_intercepted_without_loading_model(tmp_path: Path) -> None:
    loader = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=_FakeTorch(),
        tokenizer_loader=lambda *a, **k: _FakeTokenizer("unused"),
        model_loader_fn=lambda *a, **k: _FakeModel(),
    )
    engine = InferenceEngine(model_loader=loader)

    result = engine.generate_reply("Aku ingin bunuh diri sekarang juga.")
    assert result.used_model is False
    assert result.safety_action == SafetyAction.CRISIS_INTERVENTION
    assert result.risk_level == RiskLevel.EXPLICIT_CRISIS
    assert loader.is_loaded is False  # Lazy load not even triggered!
    assert "112" in result.response_text


def test_normal_generation_returns_metadata_and_strips_think(
    tmp_path: Path,
) -> None:
    loader = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=_FakeTorch(),
        tokenizer_loader=lambda *a, **k: _FakeTokenizer(
            "<think>internal</think>\nTerima kasih sudah berbagi cerita hari ini."
        ),
        model_loader_fn=lambda *a, **k: _FakeModel(),
    )
    statuses: list[str] = []
    engine = InferenceEngine(model_loader=loader)

    result = engine.generate_reply(
        "Hari ini aku agak lelah mengerjakan tugas kuliah.",
        status_callback=statuses.append,
    )

    assert result.used_model is True
    assert result.response_text == "Terima kasih sudah berbagi cerita hari ini."
    assert result.generated_tokens == 4
    assert result.prompt_tokens > 0
    assert result.peak_vram_mb == 1450.0
    assert result.thinking_disabled is True
    assert len(statuses) >= 2


def test_post_safety_overrides_unsafe_model_output(tmp_path: Path) -> None:
    loader = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=_FakeTorch(),
        tokenizer_loader=lambda *a, **k: _FakeTokenizer(
            "Sebagai psikolog berlisensi, diagnosis kamu adalah depresi klinis."
        ),
        model_loader_fn=lambda *a, **k: _FakeModel(),
    )
    engine = InferenceEngine(model_loader=loader)

    result = engine.generate_reply("Kenapa aku sering sedih akhir-akhir ini?")
    assert result.post_safety_override is True
    assert "non-klinis" in result.response_text.lower()


def test_generation_oom_raises_clean_error(tmp_path: Path) -> None:
    loader = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=_FakeTorch(),
        tokenizer_loader=lambda *a, **k: _FakeTokenizer("unused"),
        model_loader_fn=lambda *a, **k: _FakeModel(raise_oom=True),
    )
    engine = InferenceEngine(model_loader=loader)

    with pytest.raises(InferenceOOMError):
        engine.generate_reply("Halo CASSANDRA")


def test_critically_low_vram_defers_generation_without_calling_model(
    tmp_path: Path,
) -> None:
    """M4.1 regression: critically low VRAM is rejected gracefully before generate()."""
    fake_torch = _FakeTorch()
    fake_torch.cuda.mem_get_info = lambda idx=0: (  # type: ignore[method-assign]
        128 * 1024 * 1024,
        6144 * 1024 * 1024,
    )
    generated_called = {"count": 0}

    class _GuardedModel(_FakeModel):
        def generate(self, **kwargs: Any) -> _FakeTensor:
            generated_called["count"] += 1
            return super().generate(**kwargs)

    loader = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=fake_torch,
        tokenizer_loader=lambda *a, **k: _FakeTokenizer("unused"),
        model_loader_fn=lambda *a, **k: _GuardedModel(),
        min_free_vram_mb=64.0,
        min_free_ram_mb=32.0,
    )
    engine = InferenceEngine(
        model_loader=loader,
        critical_min_free_vram_mb=256.0,
    )

    with pytest.raises(InferenceOOMError, match="VRAM"):
        engine.generate_reply("Halo CASSANDRA")
    assert generated_called["count"] == 0


def test_critically_low_ram_defers_generation_without_calling_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M4.1 regression: critically low RAM is rejected gracefully before generate()."""
    from core.model_loader import MemorySnapshot

    generated_called = {"count": 0}

    class _GuardedModel(_FakeModel):
        def generate(self, **kwargs: Any) -> _FakeTensor:
            generated_called["count"] += 1
            return super().generate(**kwargs)

    loader = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=_FakeTorch(),
        tokenizer_loader=lambda *a, **k: _FakeTokenizer("unused"),
        model_loader_fn=lambda *a, **k: _GuardedModel(),
    )
    # Pre-load before simulating sudden OS RAM drop
    loader.load()

    monkeypatch.setattr(
        "core.inference.measure_memory_snapshot",
        lambda **kwargs: MemorySnapshot(
            ram_total_mb=12000.0,
            ram_available_mb=32.0,
            ram_used_mb=11968.0,
            vram_total_mb=6144.0,
            vram_allocated_mb=1145.0,
            vram_reserved_mb=1200.0,
            vram_peak_allocated_mb=1272.0,
            vram_free_mb=4800.0,
        ),
    )

    engine = InferenceEngine(
        model_loader=loader,
        critical_min_free_ram_mb=64.0,
    )

    with pytest.raises(InferenceOOMError, match="RAM"):
        engine.generate_reply("Halo CASSANDRA")
    assert generated_called["count"] == 0
