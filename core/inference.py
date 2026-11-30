"""Local conversational inference engine for CASSANDRA.

Coordinates SafetyGuard, PromptManager, and lazy ModelLoader without touching
any remote inference API. Serializes GPU access so multiple threads never run
generation concurrently on the same model instance.

PRIVACY: Never logs raw user messages or assistant responses in standard logs.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from core.model_loader import (
    CudaUnavailableError,
    ModelLoader,
    ModelLoaderError,
    ModelOOMError,
    _is_cuda_oom_exception,
)
from core.prompt_manager import PromptManager
from core.safety import RiskLevel, SafetyAction, SafetyGuard

logger = logging.getLogger(__name__)


class InferenceError(RuntimeError):
    """Base error raised during local text generation."""


class InferenceCancelledError(InferenceError):
    """Raised when a pending inference request is cancelled before completion."""


class InferenceOOMError(InferenceError):
    """Raised when CUDA runs out of memory during generation."""


@dataclass(frozen=True)
class InferenceResult:
    """Structured local inference output and telemetry metadata."""

    response_text: str
    latency_ms: float
    prompt_tokens: int
    generated_tokens: int
    peak_vram_mb: Optional[float]
    used_model: bool
    safety_action: SafetyAction
    risk_level: RiskLevel
    thinking_disabled: bool
    model_id: str
    device: str
    dtype: str
    post_safety_override: bool = False


class InferenceEngine:
    """Thread-safe local chat inference coordinator for CASSANDRA."""

    def __init__(
        self,
        model_loader: ModelLoader,
        prompt_manager: Optional[PromptManager] = None,
        safety_guard: Optional[SafetyGuard] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        repetition_penalty: float = 1.08,
        do_sample: bool = True,
    ) -> None:
        self._loader = model_loader
        self._prompt_manager = prompt_manager or PromptManager()
        self._safety = safety_guard or SafetyGuard()
        self._max_new_tokens = max(16, int(max_new_tokens))
        self._temperature = float(temperature)
        self._top_p = float(top_p)
        self._top_k = int(top_k)
        self._repetition_penalty = float(repetition_penalty)
        self._do_sample = bool(do_sample)
        self._inference_lock = threading.Lock()

    @classmethod
    def from_config(
        cls,
        model_loader: ModelLoader,
        config: Optional[dict[str, Any]] = None,
    ) -> "InferenceEngine":
        """Create an InferenceEngine configured from app_config.json."""
        cfg = config or {}
        inf_cfg = cfg.get("inference", {})
        prompt_manager = PromptManager(
            max_prompt_tokens=int(inf_cfg.get("max_prompt_tokens", 2048)),
            max_history_messages=int(inf_cfg.get("max_history_messages", 16)),
        )
        return cls(
            model_loader=model_loader,
            prompt_manager=prompt_manager,
            safety_guard=SafetyGuard(),
            max_new_tokens=int(inf_cfg.get("max_new_tokens", 256)),
            temperature=float(inf_cfg.get("temperature", 0.7)),
            top_p=float(inf_cfg.get("top_p", 0.8)),
            top_k=int(inf_cfg.get("top_k", 20)),
            repetition_penalty=float(inf_cfg.get("repetition_penalty", 1.08)),
            do_sample=bool(inf_cfg.get("do_sample", True)),
        )

    @property
    def model_loader(self) -> ModelLoader:
        return self._loader

    @property
    def prompt_manager(self) -> PromptManager:
        return self._prompt_manager

    @property
    def safety_guard(self) -> SafetyGuard:
        return self._safety

    @property
    def max_new_tokens(self) -> int:
        return self._max_new_tokens

    def generate_reply(
        self,
        user_message: str,
        history: Optional[Sequence[dict[str, str]]] = None,
        status_callback: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        max_new_tokens: Optional[int] = None,
    ) -> InferenceResult:
        """Generate a safe local conversational response in Indonesian.

        Must be called from a background thread (never directly on the Qt GUI thread).
        """
        cleaned_message = (user_message or "").strip()
        if not cleaned_message:
            raise ValueError("Pesan tidak boleh kosong.")

        if cancel_event is not None and cancel_event.is_set():
            raise InferenceCancelledError("Permintaan dibatalkan.")

        start_ts = time.perf_counter()

        # 1. Pre-generation safety screening (outside model weights)
        assessment = self._safety.assess_user_input(cleaned_message)
        if (
            assessment.action
            in (SafetyAction.CRISIS_INTERVENTION, SafetyAction.BLOCK_AND_REDIRECT)
            and assessment.override_response
        ):
            elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
            logger.info(
                "Inference intercepted by safety layer (risk=%s, action=%s, latency=%.1f ms)",
                assessment.risk_level.value,
                assessment.action.value,
                elapsed_ms,
            )
            return InferenceResult(
                response_text=assessment.override_response,
                latency_ms=round(elapsed_ms, 2),
                prompt_tokens=0,
                generated_tokens=0,
                peak_vram_mb=None,
                used_model=False,
                safety_action=assessment.action,
                risk_level=assessment.risk_level,
                thinking_disabled=True,
                model_id=self._loader.model_id,
                device=self._loader.device,
                dtype=self._loader.dtype_name,
                post_safety_override=False,
            )

        # 2. Acquire exclusive model lock so no concurrent GPU generation occurs
        with self._inference_lock:
            if cancel_event is not None and cancel_event.is_set():
                raise InferenceCancelledError("Permintaan dibatalkan.")

            if not self._loader.is_loaded and status_callback is not None:
                status_callback("Memuat model lokal Qwen3-0.6B...")

            try:
                model, tokenizer = self._loader.load()
            except (CudaUnavailableError, ModelOOMError, ModelLoaderError):
                raise

            if cancel_event is not None and cancel_event.is_set():
                raise InferenceCancelledError("Permintaan dibatalkan.")

            if status_callback is not None:
                status_callback("CASSANDRA sedang menyusun respons...")

            # 3. Build bounded Qwen3 non-thinking Indonesian prompt
            built = self._prompt_manager.build_prompt(
                user_message=cleaned_message,
                history=history,
                tokenizer=tokenizer,
                extra_safety_note=assessment.extra_system_instruction,
            )

            torch_module = self._loader._get_torch()
            effective_max_new = (
                max(16, int(max_new_tokens))
                if max_new_tokens is not None
                else self._max_new_tokens
            )

            try:
                cuda_available = (
                    hasattr(torch_module, "cuda")
                    and torch_module.cuda.is_available()
                )
                if cuda_available and hasattr(
                    torch_module.cuda, "reset_peak_memory_stats"
                ):
                    torch_module.cuda.reset_peak_memory_stats()

                encoded = tokenizer(
                    built.formatted_text,
                    return_tensors="pt",
                    add_special_tokens=False,
                )
                input_ids = encoded["input_ids"]
                if hasattr(input_ids, "to"):
                    encoded = {
                        k: v.to(self._loader.device) if hasattr(v, "to") else v
                        for k, v in encoded.items()
                    }
                    input_ids = encoded["input_ids"]

                prompt_token_count = int(input_ids.shape[-1])

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": effective_max_new,
                    "do_sample": self._do_sample,
                    "repetition_penalty": self._repetition_penalty,
                }
                if self._do_sample:
                    gen_kwargs["temperature"] = self._temperature
                    gen_kwargs["top_p"] = self._top_p
                    gen_kwargs["top_k"] = self._top_k

                pad_id = getattr(tokenizer, "pad_token_id", None)
                eos_id = getattr(tokenizer, "eos_token_id", None)
                if pad_id is None and eos_id is not None:
                    pad_id = eos_id
                if pad_id is not None:
                    gen_kwargs["pad_token_id"] = pad_id
                if eos_id is not None:
                    gen_kwargs["eos_token_id"] = eos_id

                ctx = (
                    torch_module.inference_mode()
                    if hasattr(torch_module, "inference_mode")
                    else nullcontext()
                )
                gen_start = time.perf_counter()
                with ctx:
                    output_ids = model.generate(**encoded, **gen_kwargs)
                if cuda_available and hasattr(torch_module.cuda, "synchronize"):
                    torch_module.cuda.synchronize()
                gen_elapsed_ms = (time.perf_counter() - gen_start) * 1000.0

                new_tokens = output_ids[0][prompt_token_count:]
                generated_token_count = int(len(new_tokens))

                raw_text = tokenizer.decode(
                    new_tokens,
                    skip_special_tokens=True,
                )
                cleaned_reply = PromptManager.strip_residual_think_tags(
                    str(raw_text)
                )

                peak_vram_mb: Optional[float] = None
                if cuda_available and hasattr(
                    torch_module.cuda, "max_memory_allocated"
                ):
                    peak_vram_mb = round(
                        torch_module.cuda.max_memory_allocated() / (1024**2), 2
                    )

                # 4. Post-generation safety verification
                post_check = self._safety.validate_assistant_output(
                    cleaned_reply, assessment=assessment
                )

                logger.info(
                    "Local inference done | prompt_tok=%d gen_tok=%d latency=%.1f ms peak_vram=%.1f MiB safety_post_ok=%s",
                    prompt_token_count,
                    generated_token_count,
                    gen_elapsed_ms,
                    peak_vram_mb or 0.0,
                    post_check.passed,
                )

                return InferenceResult(
                    response_text=post_check.final_text,
                    latency_ms=round(gen_elapsed_ms, 2),
                    prompt_tokens=prompt_token_count,
                    generated_tokens=generated_token_count,
                    peak_vram_mb=peak_vram_mb,
                    used_model=True,
                    safety_action=assessment.action,
                    risk_level=assessment.risk_level,
                    thinking_disabled=built.thinking_disabled,
                    model_id=self._loader.model_id,
                    device=self._loader.device,
                    dtype=self._loader.dtype_name,
                    post_safety_override=not post_check.passed,
                )

            except Exception as exc:
                if _is_cuda_oom_exception(exc, torch_module):
                    try:
                        if (
                            hasattr(torch_module, "cuda")
                            and torch_module.cuda.is_available()
                        ):
                            torch_module.cuda.empty_cache()
                    except Exception:
                        pass
                    msg = (
                        "Memori GPU (VRAM) penuh saat menyusun respons. "
                        "Coba kirim pesan lebih singkat atau muat ulang model."
                    )
                    logger.error("CUDA OOM during generation: %s", exc)
                    raise InferenceOOMError(msg) from exc

                logger.error("Local generation error: %s", exc)
                raise InferenceError(
                    f"Gagal menghasilkan respons lokal: {exc}"
                ) from exc
