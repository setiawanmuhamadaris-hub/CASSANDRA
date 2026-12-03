"""Local conversational inference engine for CASSANDRA.

Coordinates SafetyGuard, PromptManager, and lazy ModelLoader without touching
any remote inference API. Serializes GPU access so multiple threads never run
generation concurrently on the same model instance.

PRIVACY: Never logs raw user messages or assistant responses in standard logs.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from core.model_loader import (
    AdapterLoadError,
    CudaUnavailableError,
    ModelLoader,
    ModelLoaderError,
    ModelOOMError,
    _is_cuda_oom_exception,
    measure_memory_snapshot,
)
from core.model_monitor import ModelMonitor
from core.prompt_manager import PROMPT_VERSION, PromptManager
from core.safety import SAFETY_POLICY_VERSION, RiskLevel, SafetyAction, SafetyGuard

logger = logging.getLogger(__name__)

_ECHO_TOK_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _is_near_duplicate_of_last_assistant(
    reply_text: str,
    history: Optional[Sequence[dict[str, str]]],
) -> bool:
    """Detect when a small LLM copies the immediately preceding assistant turn verbatim."""
    if not reply_text or not history:
        return False
    prev_assistant = ""
    for item in reversed(history):
        if isinstance(item, dict) and str(item.get("role", "")).strip().lower() == "assistant":
            prev_assistant = str(item.get("content", "")).strip()
            if prev_assistant:
                break
    if len(prev_assistant) < 40 or len(reply_text.strip()) < 40:
        return False

    norm_new = " ".join(reply_text.strip().lower().split())
    norm_prev = " ".join(prev_assistant.lower().split())
    if norm_new == norm_prev:
        return True

    new_toks = set(_ECHO_TOK_RE.findall(norm_new))
    prev_toks = set(_ECHO_TOK_RE.findall(norm_prev))
    if not new_toks or not prev_toks:
        return False
    jaccard = len(new_toks & prev_toks) / max(1, len(new_toks | prev_toks))
    return jaccard >= 0.88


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
    request_id: str = ""
    adapter_sha256: Optional[str] = None
    tokens_per_second: Optional[float] = None
    retrieved_memory_ids: tuple[str, ...] = ()
    resolution_source: str = "model"  # 'model', 'personal_memory', 'safety_layer'


class InferenceEngine:
    """Thread-safe local chat inference coordinator for CASSANDRA."""

    def __init__(
        self,
        model_loader: ModelLoader,
        prompt_manager: Optional[PromptManager] = None,
        safety_guard: Optional[SafetyGuard] = None,
        monitor: Optional[ModelMonitor] = None,
        memory_retriever: Optional[Any] = None,
        personal_fact_resolver: Optional[Any] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        repetition_penalty: float = 1.08,
        do_sample: bool = True,
        critical_min_free_ram_mb: float = 64.0,
        critical_min_free_vram_mb: float = 256.0,
        max_memory_context_tokens: int = 220,
    ) -> None:
        self._loader = model_loader
        self._prompt_manager = prompt_manager or PromptManager()
        self._safety = safety_guard or SafetyGuard()
        self._monitor = monitor
        self._memory_retriever = memory_retriever
        if personal_fact_resolver is not None:
            self._fact_resolver = personal_fact_resolver
        elif memory_retriever is not None and hasattr(memory_retriever, "manager"):
            from continual_learning.memory.personal_fact_resolver import (
                PersonalFactResolver,
            )

            self._fact_resolver = PersonalFactResolver(manager=memory_retriever.manager)
        else:
            self._fact_resolver = None
        self._max_new_tokens = max(16, int(max_new_tokens))
        self._temperature = float(temperature)
        self._top_p = float(top_p)
        self._top_k = int(top_k)
        self._repetition_penalty = float(repetition_penalty)
        self._do_sample = bool(do_sample)
        self._critical_min_free_ram_mb = float(critical_min_free_ram_mb)
        self._critical_min_free_vram_mb = float(critical_min_free_vram_mb)
        self._max_memory_context_tokens = max(48, int(max_memory_context_tokens))
        self._inference_lock = threading.Lock()

    @classmethod
    def from_config(
        cls,
        model_loader: ModelLoader,
        config: Optional[dict[str, Any]] = None,
        monitor: Optional[ModelMonitor] = None,
        memory_retriever: Optional[Any] = None,
        personal_fact_resolver: Optional[Any] = None,
    ) -> "InferenceEngine":
        """Create an InferenceEngine configured from app_config.json."""
        cfg = config or {}
        inf_cfg = cfg.get("inference", {})
        mem_cfg = cfg.get("memory", {})
        prompt_manager = PromptManager(
            max_prompt_tokens=int(inf_cfg.get("max_prompt_tokens", 2048)),
            max_history_messages=int(inf_cfg.get("max_history_messages", 16)),
        )
        return cls(
            model_loader=model_loader,
            prompt_manager=prompt_manager,
            safety_guard=SafetyGuard(),
            monitor=monitor,
            memory_retriever=memory_retriever,
            personal_fact_resolver=personal_fact_resolver,
            max_new_tokens=int(inf_cfg.get("max_new_tokens", 256)),
            temperature=float(inf_cfg.get("temperature", 0.7)),
            top_p=float(inf_cfg.get("top_p", 0.8)),
            top_k=int(inf_cfg.get("top_k", 20)),
            repetition_penalty=float(inf_cfg.get("repetition_penalty", 1.08)),
            do_sample=bool(inf_cfg.get("do_sample", True)),
            max_memory_context_tokens=int(mem_cfg.get("max_context_tokens", 220)),
        )

    @property
    def memory_retriever(self) -> Optional[Any]:
        return self._memory_retriever

    @property
    def personal_fact_resolver(self) -> Optional[Any]:
        return self._fact_resolver

    @property
    def monitor(self) -> Optional[ModelMonitor]:
        return self._monitor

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
        request_id = str(uuid.uuid4())
        active_model_id = self._loader.active_model_id
        adapter_sha256 = self._loader.adapter_sha256

        def _safe_log(
            *,
            status: str,
            latency_ms: float,
            device: str,
            input_tokens: int = 0,
            output_tokens: int = 0,
            tokens_per_second: Optional[float] = None,
            peak_vram_mb: Optional[float] = None,
            error_type: Optional[str] = None,
            torch_mod: Any = None,
        ) -> None:
            if self._monitor is None:
                return
            self._monitor.log_inference(
                request_id=request_id,
                model_id=active_model_id,
                adapter_sha256=adapter_sha256,
                prompt_version=PROMPT_VERSION,
                safety_policy_version=SAFETY_POLICY_VERSION,
                device=device,
                inference_status=status,
                latency_ms=latency_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                tokens_per_second=tokens_per_second,
                peak_vram_mb=peak_vram_mb,
                error_type=error_type,
                torch_module=torch_mod,
            )

        # 1. Pre-generation safety screening (outside model weights)
        assessment = self._safety.assess_user_input(cleaned_message)
        if (
            assessment.action
            in (SafetyAction.CRISIS_INTERVENTION, SafetyAction.BLOCK_AND_REDIRECT)
            and assessment.override_response
        ):
            elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
            logger.info(
                "Inference intercepted by safety layer (req=%s, risk=%s, action=%s, latency=%.1f ms)",
                request_id[:8],
                assessment.risk_level.value,
                assessment.action.value,
                elapsed_ms,
            )
            _safe_log(
                status="safety_intercepted",
                latency_ms=elapsed_ms,
                device="safety_local",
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
                model_id=active_model_id,
                device=self._loader.device,
                dtype=self._loader.dtype_name,
                post_safety_override=False,
                request_id=request_id,
                adapter_sha256=adapter_sha256,
                tokens_per_second=None,
                resolution_source="safety_layer",
            )

        # 1.5 Deterministic personal fact lookup from verified local SQLite memories
        if self._fact_resolver is not None:
            try:
                resolution = self._fact_resolver.resolve(
                    cleaned_message, request_id=request_id
                )
            except Exception as exc:
                logger.warning(
                    "PersonalFactResolver skipped safely (%s): %s",
                    type(exc).__name__,
                    exc,
                )
                resolution = None

            if resolution is not None and resolution.matched:
                elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
                logger.info(
                    "Personal fact resolved deterministically | req=%s intent=%s status=%s mem_hits=%d latency=%.1f ms",
                    request_id[:8],
                    resolution.intent.value if resolution.intent else "none",
                    resolution.status,
                    len(resolution.memory_ids),
                    elapsed_ms,
                )
                _safe_log(
                    status="success",
                    latency_ms=elapsed_ms,
                    device="memory_local",
                )
                return InferenceResult(
                    response_text=resolution.response_text,
                    latency_ms=round(elapsed_ms, 2),
                    prompt_tokens=0,
                    generated_tokens=0,
                    peak_vram_mb=None,
                    used_model=False,
                    safety_action=assessment.action,
                    risk_level=assessment.risk_level,
                    thinking_disabled=True,
                    model_id=active_model_id,
                    device="memory_local",
                    dtype=self._loader.dtype_name,
                    post_safety_override=False,
                    request_id=request_id,
                    adapter_sha256=adapter_sha256,
                    tokens_per_second=None,
                    retrieved_memory_ids=resolution.memory_ids,
                    resolution_source="personal_memory",
                )

        # 2. Acquire exclusive model lock so no concurrent GPU generation occurs
        with self._inference_lock:
            active_model_id = self._loader.active_model_id
            adapter_sha256 = self._loader.adapter_sha256

            if cancel_event is not None and cancel_event.is_set():
                _safe_log(
                    status="cancelled",
                    latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    device=self._loader.device,
                    error_type="InferenceCancelledError",
                )
                raise InferenceCancelledError("Permintaan dibatalkan.")

            if not self._loader.is_loaded and status_callback is not None:
                status_callback(f"Memuat model lokal {active_model_id}...")

            try:
                model, tokenizer = self._loader.load()
            except (
                CudaUnavailableError,
                ModelOOMError,
                AdapterLoadError,
                ModelLoaderError,
            ) as exc:
                _safe_log(
                    status="error",
                    latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    device=self._loader.device,
                    error_type=type(exc).__name__,
                )
                raise

            if cancel_event is not None and cancel_event.is_set():
                _safe_log(
                    status="cancelled",
                    latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    device=self._loader.device,
                    error_type="InferenceCancelledError",
                )
                raise InferenceCancelledError("Permintaan dibatalkan.")

            if status_callback is not None:
                status_callback("CASSANDRA sedang menyusun respons...")

            # 3. Retrieve relevant bounded personal memories locally (fail-safe)
            memory_context_block: Optional[str] = None
            retrieved_memory_ids: tuple[str, ...] = ()
            if self._memory_retriever is not None:
                try:
                    retrieval = self._memory_retriever.retrieve(
                        cleaned_message,
                        request_id=request_id,
                        max_context_tokens=self._max_memory_context_tokens,
                        tokenizer=tokenizer,
                    )
                    if retrieval.context_block:
                        memory_context_block = retrieval.context_block
                        retrieved_memory_ids = retrieval.memory_ids
                except Exception as exc:
                    logger.warning(
                        "Personal memory retrieval skipped safely (%s): %s",
                        type(exc).__name__,
                        exc,
                    )

            # 4. Build bounded Qwen3 non-thinking Indonesian prompt
            built = self._prompt_manager.build_prompt(
                user_message=cleaned_message,
                history=history,
                tokenizer=tokenizer,
                extra_safety_note=assessment.extra_system_instruction,
                memory_context=memory_context_block,
                max_memory_tokens=self._max_memory_context_tokens,
            )

            torch_module = self._loader._get_torch()
            effective_max_new = (
                max(16, int(max_new_tokens))
                if max_new_tokens is not None
                else self._max_new_tokens
            )
            prompt_token_count = 0

            # Guard against critically low memory before allocating generation tensors
            mem_pre = measure_memory_snapshot(
                torch_module=torch_module, allow_import=False
            )
            if (
                mem_pre.vram_free_mb is not None
                and mem_pre.vram_free_mb < self._critical_min_free_vram_mb
            ):
                err_msg = (
                    f"Memori GPU (VRAM) sangat rendah ({mem_pre.vram_free_mb:.0f} MiB bebas). "
                    "Inferensi ditunda sementara agar aplikasi tetap stabil."
                )
                _safe_log(
                    status="error",
                    latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    device=self._loader.device,
                    error_type="InferenceOOMError",
                    torch_mod=torch_module,
                )
                raise InferenceOOMError(err_msg)
            if (
                mem_pre.ram_available_mb is not None
                and mem_pre.ram_available_mb < self._critical_min_free_ram_mb
            ):
                err_msg = (
                    f"RAM sistem sangat rendah ({mem_pre.ram_available_mb:.0f} MiB bebas). "
                    "Tutup aplikasi berat lain lalu kirim pesan kembali."
                )
                _safe_log(
                    status="error",
                    latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    device=self._loader.device,
                    error_type="InferenceOOMError",
                    torch_mod=torch_module,
                )
                raise InferenceOOMError(err_msg)

            encoded: Any = None
            input_ids: Any = None
            output_ids: Any = None
            new_tokens: Any = None

            try:
                cuda_available = (
                    hasattr(torch_module, "cuda")
                    and torch_module.cuda.is_available()
                )
                effective_device = self._loader.device if cuda_available else "cpu"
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
                tps = (
                    round(generated_token_count / (gen_elapsed_ms / 1000.0), 2)
                    if generated_token_count > 0 and gen_elapsed_ms > 0
                    else None
                )

                raw_text = tokenizer.decode(
                    new_tokens,
                    skip_special_tokens=True,
                )
                cleaned_reply = PromptManager.strip_markdown_markers(
                    PromptManager.strip_residual_think_tags(str(raw_text))
                )

                # Guard against small-LLM in-context verbatim echoing of the prior assistant turn
                if _is_near_duplicate_of_last_assistant(cleaned_reply, history):
                    logger.info(
                        "Detected near-duplicate of prior assistant turn (req=%s); regenerating cleanly.",
                        request_id[:8],
                    )
                    retry_built = self._prompt_manager.build_prompt(
                        user_message=cleaned_message,
                        history=None,
                        tokenizer=tokenizer,
                        extra_safety_note=assessment.extra_system_instruction,
                        memory_context=memory_context_block,
                        max_memory_tokens=self._max_memory_context_tokens,
                    )
                    retry_encoded = tokenizer(
                        retry_built.formatted_text,
                        return_tensors="pt",
                        add_special_tokens=False,
                    )
                    retry_input_ids = retry_encoded["input_ids"]
                    if hasattr(retry_input_ids, "to"):
                        retry_encoded = {
                            k: v.to(self._loader.device) if hasattr(v, "to") else v
                            for k, v in retry_encoded.items()
                        }
                        retry_input_ids = retry_encoded["input_ids"]
                    retry_prompt_tok = int(retry_input_ids.shape[-1])
                    retry_kwargs = dict(gen_kwargs)
                    retry_kwargs["repetition_penalty"] = max(
                        float(gen_kwargs.get("repetition_penalty", 1.08)), 1.18
                    )
                    if retry_kwargs.get("do_sample", False):
                        retry_kwargs["temperature"] = max(
                            float(retry_kwargs.get("temperature", 0.7)), 0.85
                        )
                    retry_start = time.perf_counter()
                    with ctx:
                        retry_out = model.generate(**retry_encoded, **retry_kwargs)
                    if cuda_available and hasattr(torch_module.cuda, "synchronize"):
                        torch_module.cuda.synchronize()
                    gen_elapsed_ms += (time.perf_counter() - retry_start) * 1000.0
                    retry_new = retry_out[0][retry_prompt_tok:]
                    retry_gen_tokens = int(len(retry_new))
                    retry_text = PromptManager.strip_markdown_markers(
                        PromptManager.strip_residual_think_tags(
                            str(tokenizer.decode(retry_new, skip_special_tokens=True))
                        )
                    )
                    del retry_new
                    del retry_out
                    del retry_input_ids
                    del retry_encoded
                    if retry_text:
                        cleaned_reply = retry_text
                        generated_token_count = retry_gen_tokens
                        tps = (
                            round(generated_token_count / (gen_elapsed_ms / 1000.0), 2)
                            if generated_token_count > 0 and gen_elapsed_ms > 0
                            else tps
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
                    "Local inference done | req=%s model=%s prompt_tok=%d gen_tok=%d mem_hits=%d latency=%.1f ms peak_vram=%.1f MiB safety_post_ok=%s",
                    request_id[:8],
                    active_model_id,
                    prompt_token_count,
                    generated_token_count,
                    len(retrieved_memory_ids),
                    gen_elapsed_ms,
                    peak_vram_mb or 0.0,
                    post_check.passed,
                )

                _safe_log(
                    status="success",
                    latency_ms=gen_elapsed_ms,
                    device=effective_device,
                    input_tokens=prompt_token_count,
                    output_tokens=generated_token_count,
                    tokens_per_second=tps,
                    peak_vram_mb=peak_vram_mb,
                    torch_mod=torch_module,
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
                    model_id=active_model_id,
                    device=effective_device,
                    dtype=self._loader.dtype_name,
                    post_safety_override=not post_check.passed,
                    request_id=request_id,
                    adapter_sha256=adapter_sha256,
                    tokens_per_second=tps,
                    retrieved_memory_ids=retrieved_memory_ids,
                )

            except Exception as exc:
                err_elapsed = (time.perf_counter() - start_ts) * 1000.0
                if _is_cuda_oom_exception(exc, torch_module):
                    try:
                        if (
                            hasattr(torch_module, "cuda")
                            and torch_module.cuda.is_available()
                        ):
                            torch_module.cuda.empty_cache()
                    except Exception:
                        pass
                    _safe_log(
                        status="error",
                        latency_ms=err_elapsed,
                        device=self._loader.device,
                        input_tokens=prompt_token_count,
                        error_type="InferenceOOMError",
                        torch_mod=torch_module,
                    )
                    msg = (
                        "Memori GPU (VRAM) penuh saat menyusun respons. "
                        "Coba kirim pesan lebih singkat atau muat ulang model."
                    )
                    logger.error("CUDA OOM during generation: %s", exc)
                    raise InferenceOOMError(msg) from exc

                _safe_log(
                    status="error",
                    latency_ms=err_elapsed,
                    device=self._loader.device,
                    input_tokens=prompt_token_count,
                    error_type=type(exc).__name__,
                    torch_mod=torch_module,
                )
                logger.error("Local generation error: %s", exc)
                raise InferenceError(
                    f"Gagal menghasilkan respons lokal: {exc}"
                ) from exc
            finally:
                # Release intermediate generation tensors promptly between turns
                del new_tokens
                del output_ids
                del input_ids
                del encoded
