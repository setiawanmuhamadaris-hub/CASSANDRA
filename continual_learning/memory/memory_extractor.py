"""Structured local personal memory extraction for CASSANDRA (M4.2).

Extracts explicit, meaningful personal context from completed user turns using
local processing only.

Design highlights:
- Never saves every user message; requires explicit self-statements above the
  meaningful-memory confidence threshold.
- Deterministic structured Indonesian + English extraction runs fast (<5 ms,
  zero extra VRAM, zero risk of 0.6B hallucination).
- Optional sequential local LLM extraction hook (using the SAME already-loaded
  model, never a second instance) with strict JSON schema validation and
  groundedness cross-checking against the user utterance.
- Every candidate passes ``MemoryPolicy`` before persistence.
- Never raises unhandled exceptions that could disrupt chat inference.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from continual_learning.memory.memory_manager import (
    MemoryCandidate,
    MemoryManager,
    MemorySaveOutcome,
)
from continual_learning.memory.memory_policy import MemoryCategory, MemoryPolicy

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")
_PUNCT_STRIP = " \t\r\n.,!?;:\"'()[]{}"


@dataclass(frozen=True)
class ExtractionBatchResult:
    """Structured summary of processing a single completed user turn."""

    source_request_id: Optional[str]
    status: str  # 'completed', 'skipped_paused', 'no_candidates', 'error'
    saved_items: tuple[MemorySaveOutcome, ...] = ()
    updated_items: tuple[MemorySaveOutcome, ...] = ()
    duplicate_count: int = 0
    rejected_policy_count: int = 0
    rejected_low_confidence_count: int = 0
    candidates_found: int = 0
    latency_ms: float = 0.0
    error_type: Optional[str] = None

    @property
    def total_persisted(self) -> int:
        return len(self.saved_items) + len(self.updated_items)

    @property
    def persisted_categories(self) -> tuple[str, ...]:
        cats: list[str] = []
        for outcome in (*self.saved_items, *self.updated_items):
            if outcome.memory and outcome.memory.category not in cats:
                cats.append(outcome.memory.category)
        return tuple(cats)


def _clean_phrase(raw: str, max_len: int = 160) -> str:
    cleaned = _WS_RE.sub(" ", (raw or "").strip()).strip(_PUNCT_STRIP)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    return cleaned


def _slug_key(prefix: str, value: str, max_slug_len: int = 36) -> str:
    tokens = re.findall(r"[a-z0-9]+", value.lower())
    stop = {
        "yang", "dan", "atau", "di", "ke", "dari", "untuk", "dengan",
        "aku", "saya", "kamu", "the", "a", "an", "my", "to", "of", "in",
        "on", "for", "with", "sedang", "lagi", "ini", "itu",
    }
    kept = [t for t in tokens if t not in stop][:4]
    if not kept:
        kept = tokens[:3] or ["item"]
    slug = "_".join(kept)[:max_slug_len].strip("_")
    return f"{prefix}.{slug}" if slug else prefix


def _format_major_label(raw: str) -> str:
    """Normalize lowercase major names to Title Case while preserving acronyms."""
    cleaned = _clean_phrase(raw, max_len=80)
    if not cleaned:
        return ""
    if cleaned.islower():
        small = {"dan", "of", "and", "in", "for"}
        words = cleaned.split()
        return " ".join(
            w if (i > 0 and w in small) else w.capitalize()
            for i, w in enumerate(words)
        )
    return cleaned


def _split_clauses(text: str) -> list[str]:
    """Split utterance into short self-contained clauses for cleaner extraction."""
    parts = re.split(r"[.!?\n;]+", text)
    clauses: list[str] = []
    for part in parts:
        cleaned = part.strip()
        if not cleaned:
            continue
        # Also split comma-separated self-introduction clauses so e.g.
        # "tapi kita belum kenalan, kenalin aku Aris, aku mahasiswa ..." yields clean units.
        sub_parts = [s.strip() for s in cleaned.split(",") if s and s.strip()]
        if len(sub_parts) > 1:
            clauses.extend(sub_parts)
        else:
            clauses.append(cleaned)
    return clauses


# --- Structured Indonesian + English explicit self-statement patterns ---

_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Explicit self-introductions (Indonesian + English) — MUST refer to self (aku/saya/namaku/my),
    # never allowing "kenalin temanku Budi" to capture another person's name.
    re.compile(
        r"\b(?:nama(?:ku|\s+(?:saya|aku))|panggil\s+(?:aku|saya)"
        r"|(?:per)?kenal(?:in|kan)\s+(?:nama(?:ku|\s+(?:saya|aku))|aku|saya)"
        r"|my\s+name\s+is|call\s+me)\s*"
        r"(?:adalah|itu|aja|saja)?\s*([A-Za-z][A-Za-z'\-]{1,24}(?:\s+[A-Za-z][A-Za-z'\-]{1,20}){0,2})",
        re.IGNORECASE,
    ),
    # Direct self-intro "aku Aris" / "Aku Aris" / "saya Aris" / "I'm Aris" ONLY at clause/greeting start
    # with an explicitly capitalized proper name.
    re.compile(
        r"(?:^|(?:[Hh]alo|[Hh]ai|[Hh]i|[Hh]ello|[Hh]ey|[Kk]enalan|[Pp]erkenalkan|[Kk]enalin)\s*[,!]?\s*)"
        r"(?:[Aa]ku|[Ss]aya|I'm|I\s+am)\s+([A-Z][a-z'\-]{1,22}(?:\s+[A-Z][a-z'\-]{1,20})?)"
        r"(?=\s*(?:$|[,.!?;]|(?:dari|mahasiswa|mahasiswi|kuliah|kerja|bekerja|tinggal|asal|dan|from|a\s+student)\b))",
    ),
)

_LOCATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:aku|saya)\s+(?:tinggal|berdomisili|asal|berasal)\s+(?:di|dari)\s+"
        r"([A-Za-z][A-Za-z\s\-]{2,40})(?=$|,|\s+(?:dan|tapi|sekarang|untuk|karena)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i\s+live\s+in|i'?m\s+from|i\s+am\s+based\s+in)\s+"
        r"([A-Za-z][A-Za-z\s\-]{2,40})(?=$|,|\s+(?:and|but|now)\b)",
        re.IGNORECASE,
    ),
)

_EDUCATION_MAJOR_INSTITUTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "aku mahasiswa teknik informatika di UDINUS", "saya kuliah jurusan Sistem Informasi di UI"
    re.compile(
        r"\b(?:aku|saya)\s+(?:adalah\s+)?(?:mahasiswa|mahasiswi|kuliah|studi|belajar)\s+"
        r"(?:jurusan\s+|prodi\s+)?([A-Za-z][A-Za-z\s&\-]{2,60}?)\s+di\s+"
        r"([A-Za-z0-9][A-Za-z0-9\s.\-&']{1,60})(?=$|[,!?.;])",
        re.IGNORECASE,
    ),
    # English: "I study Computer Science at UDINUS", "I'm a Computer Science student at MIT"
    re.compile(
        r"\b(?:i\s+(?:study|am\s+studying|am\s+majoring\s+in)|i'?m\s+(?:studying|majoring\s+in))\s+"
        r"([A-Za-z][A-Za-z\s&\-]{2,60}?)\s+at\s+"
        r"([A-Za-z0-9][A-Za-z0-9\s.\-&']{1,60})(?=$|[,!?.;])",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i'?m|i\s+am)\s+a\s+([A-Za-z][A-Za-z\s&\-]{2,50}?)\s+student\s+at\s+"
        r"([A-Za-z0-9][A-Za-z0-9\s.\-&']{1,60})(?=$|[,!?.;])",
        re.IGNORECASE,
    ),
)

_EDUCATION_INSTITUTION_ONLY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:aku|saya)\s+(?:kuliah|studi|mahasiswa|mahasiswi)\s+(?:di\s+)?"
        r"((?:universitas|institut|politeknik|kampus|sekolah\s+tinggi)\s+[A-Za-z0-9\s.\-&']{2,55}|[A-Z]{2,12})\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:aku|saya)\s+kuliah\s+di\s+([A-Za-z0-9][A-Za-z0-9\s.\-&']{1,60})(?=$|[,!?.;])",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i\s+(?:study|go\s+to\s+university|attend))\s+(?:at\s+)?([A-Za-z0-9][A-Za-z0-9\s.\-&']{2,60})(?=$|[,!?.;])",
        re.IGNORECASE,
    ),
)

_EDUCATION_MAJOR_ONLY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:aku|saya)\s+(?:kuliah\s+|mahasiswa\s+|mahasiswi\s+)?(?:jurusan|prodi)\s+"
        r"([A-Za-z][A-Za-z\s&\-]{2,60})(?=$|[,!?.;])",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:my\s+major\s+is|i'?m\s+majoring\s+in|i\s+major\s+in)\s+([A-Za-z][A-Za-z\s&\-]{2,60})(?=$|[,!?.;])",
        re.IGNORECASE,
    ),
)

_EDUCATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:aku|saya)\s+(?:sedang|lagi)\s+(?:mengerjakan|nyusun|menyusun|fokus)\s+"
        r"((?:skripsi|tesis|disertasi|tugas\s+akhir)[^,.!?]{0,90})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:aku|saya)\s+(?:kuliah|mahasiswa|mahasiswi|studi|belajar)\s+"
        r"(?:jurusan\s+|prodi\s+|di\s+)?([^,.!?]{3,90})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i'?m|i\s+am)\s+(?:studying|a\s+student\s+in|majoring\s+in)\s+([^,.!?]{3,90})",
        re.IGNORECASE,
    ),
)

_WORK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:aku|saya)\s+(?:bekerja|kerja)\s+(?:sebagai|di|menjadi)\s+([^,.!?]{3,90})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:pekerjaan(?:ku|\s+saya)|profesi(?:ku|\s+saya))\s+(?:adalah|sebagai)?\s*([^,.!?]{3,80})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i\s+work\s+(?:as|at)|my\s+job\s+is)\s+([^,.!?]{3,90})",
        re.IGNORECASE,
    ),
)

_PROJECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:aku|saya)\s+(?:juga\s+)?(?:sedang|lagi)\s+(?:mengerjakan|membangun|mengembangkan|bikin|membuat)\s+"
        r"((?:proyek|project|aplikasi|sistem|website|produk|riset|penelitian|bot|game)[^,.!?]{0,110})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:proyek|project)\s+(?:pribadi(?:ku|\s+saya)?|utama(?:ku|\s+saya)?|ku|saya)\s+"
        r"(?:adalah|itu|bernama|namanya|tentang)?\s*([^,.!?]{3,110})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i'?m|i\s+am)\s+(?:currently\s+)?(?:working\s+on|building|developing)\s+"
        r"((?:a\s+|an\s+|my\s+)?(?:project|app|system|website|tool|research)[^,.!?]{0,110})",
        re.IGNORECASE,
    ),
)

_GOAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:target(?:ku|\s+saya|\s+aku)|tujuan(?:ku|\s+saya|\s+aku)|resolusi(?:ku|\s+saya))\s+"
        r"(?:tahun\s+ini\s+|bulan\s+ini\s+)?(?:adalah|ingin|mau|untuk)?\s*([^,.!?]{4,120})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:aku|saya)\s+(?:punya\s+target|berencana|ingin\s+mencapai|mau\s+menyelesaikan)\s+"
        r"([^,.!?]{4,120})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:my\s+goal\s+is\s+(?:to\s+)?|i\s+want\s+to\s+achieve)\s+([^,.!?]{4,120})",
        re.IGNORECASE,
    ),
)

_PREFERENCE_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "preference.response_length",
        re.compile(
            r"\b(?:aku|saya)\s+(?:lebih\s+suka|suka|pilih|maunya|ingin)\s+"
            r"(?:jawaban|respons|balasan|penjelasan)\s+(?:yang\s+)?(singkat|ringkas|pendek|padat|to\s+the\s+point|langsung\s+ke\s+inti|detail|mendalam|panjang)\b",
            re.IGNORECASE,
        ),
        "Preferensi panjang respons: {val}",
    ),
    (
        "preference.response_length",
        re.compile(
            r"\b(?:tolong|mohon|please)\s+(?:jawab|balas|jelaskan)\s+(?:dengan\s+)?(singkat|ringkas|padat|langsung\s+ke\s+inti|detail|mendalam|briefly|concisely)\b",
            re.IGNORECASE,
        ),
        "Preferensi panjang respons: {val}",
    ),
    (
        "preference.communication_style",
        re.compile(
            r"\b(?:aku|saya)\s+(?:lebih\s+suka|suka|nyaman)\s+(?:gaya\s+|bahasa\s+|ngobrol\s+|komunikasi\s+)(?:yang\s+)?([^,.!?]{3,70})",
            re.IGNORECASE,
        ),
        "Preferensi gaya komunikasi: {val}",
    ),
    (
        "preference.communication_style",
        re.compile(
            r"\b(?:i\s+prefer|please\s+keep)\s+(?:responses?|replies?|answers?)\s+([^,.!?]{3,70})",
            re.IGNORECASE,
        ),
        "Preferensi komunikasi: {val}",
    ),
    (
        "preference.listening_first",
        re.compile(
            r"\b(?:aku|saya)\s+(?:cuma|hanya)\s+(?:mau|ingin)\s+(?:didengarkan|cerita|curhat)\s*(?:tanpa\s+saran|dulu)?\b",
            re.IGNORECASE,
        ),
        "Lebih nyaman didengarkan terlebih dahulu sebelum diberi saran",
    ),
)

_ROUTINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:setiap|tiap)\s+(pagi|siang|sore|malam|hari|minggu|akhir\s+pekan|senin|selasa|rabu|kamis|jumat|sabtu)\s+"
        r"(?:aku|saya)\s+(?:biasanya\s+|selalu\s+|sering\s+)?([^,.!?]{4,100})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:rutinitas(?:ku|\s+saya)|kebiasaan(?:ku|\s+saya))\s+(?:adalah|yaitu)?\s*([^,.!?]{4,100})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:every\s+(?:morning|evening|night|day|week))\s+i\s+(?:usually\s+|always\s+)?([^,.!?]{4,100})",
        re.IGNORECASE,
    ),
)

_TEMPORARY_COMMITMENT_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (
        re.compile(
            r"\b(besok|tomorrow)\s+(?:aku|saya|i)\s+(?:ada|punya|harus|mau|akan|have)\s+([^,.!?]{4,110})",
            re.IGNORECASE,
        ),
        2,
    ),
    (
        re.compile(
            r"\b(?:aku|saya)\s+(?:ada|punya|harus\s+menyelesaikan)\s+"
            r"((?:deadline|rapat|meeting|presentasi|ujian|wawancara|interview|tugas)[^,.!?]{0,95})\s+"
            r"(besok|hari\s+ini|lusa|minggu\s+ini|pekan\s+ini)\b",
            re.IGNORECASE,
        ),
        5,
    ),
    (
        re.compile(
            r"\b(minggu\s+ini|pekan\s+ini|this\s+week)\s+(?:aku|saya|i)\s+(?:ada|punya|harus|fokus|need\s+to)\s+([^,.!?]{4,110})",
            re.IGNORECASE,
        ),
        7,
    ),
    (
        re.compile(
            r"\b(hari\s+ini|today)\s+(?:aku|saya|i)\s+(?:harus|perlu|mau|akan)\s+"
            r"((?:menyelesaikan|kerjakan|kumpulkan|presentasi|rapat|meeting|finish|submit)[^,.!?]{2,100})",
            re.IGNORECASE,
        ),
        2,
    ),
)

_NAME_BLACKLIST: frozenset[str] = frozenset(
    {
        "sedang", "lagi", "merasa", "capek", "lelah", "sedih", "senang",
        "sibuk", "bingung", "stres", "cemas", "disini", "sini", "aku",
        "saya", "kamu", "cassandra", "tidak", "bukan", "ingin", "mau",
        "punya", "ada", "bisa", "harus", "belum", "sudah", "tired", "sad",
        "happy", "busy", "working", "here", "mahasiswa", "mahasiswi",
        "pelajar", "pekerja", "karyawan", "teman", "temanku", "sahabat",
        "dokter", "student", "engineer", "developer", "orang", "seorang",
    }
)


class MemoryExtractor:
    """Extracts structured personal memory candidates from user messages locally.

    Never instantiates a second LLM. An optional ``llm_extract_fn`` callback may
    be supplied to run structured JSON extraction using the existing already-loaded
    local model on the sequential worker thread.
    """

    def __init__(
        self,
        manager: MemoryManager,
        policy: Optional[MemoryPolicy] = None,
        min_confidence: float = 0.65,
        llm_extract_fn: Optional[Callable[[str], str]] = None,
    ) -> None:
        self._manager = manager
        self._policy = policy or manager.policy
        self._min_confidence = max(0.0, min(1.0, float(min_confidence)))
        self._llm_extract_fn = llm_extract_fn

    def extract_candidates(
        self,
        user_message: str,
        *,
        source_request_id: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> list[MemoryCandidate]:
        """Extract structured memory candidates from a single user message."""
        text = (user_message or "").strip()
        if len(text) < 4:
            return []

        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        candidates: list[MemoryCandidate] = []
        seen_keys: set[tuple[str, str]] = set()

        def _add(cand: MemoryCandidate) -> None:
            sig = (cand.category, cand.memory_key)
            if sig not in seen_keys:
                seen_keys.add(sig)
                candidates.append(cand)

        for clause in _split_clauses(text):
            # 1. Profile — Name
            for pat in _NAME_PATTERNS:
                m = pat.search(clause)
                if m:
                    raw_match = re.split(
                        r"\b(?:dan|tapi|tetapi|yang|dari|di|aku|saya|and|but|who|from|in)\b",
                        m.group(1),
                        maxsplit=1,
                        flags=re.IGNORECASE,
                    )[0]
                    raw_name = _clean_phrase(raw_match, max_len=40)
                    first_word = raw_name.split()[0].lower() if raw_name else ""
                    if raw_name and len(raw_name) >= 2 and first_word not in _NAME_BLACKLIST:
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.PROFILE.value,
                                memory_key="profile.name",
                                memory_value=raw_name,
                                confidence=0.92,
                                importance=0.85,
                                source_request_id=source_request_id,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        break

            # 2. Profile — Location
            for pat in _LOCATION_PATTERNS:
                m = pat.search(clause)
                if m:
                    loc = _clean_phrase(m.group(1), max_len=60)
                    if len(loc) >= 3:
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.PROFILE.value,
                                memory_key="profile.location",
                                memory_value=loc,
                                confidence=0.85,
                                importance=0.60,
                                source_request_id=source_request_id,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        break

            # 3. Education — structured major + institution extraction
            edu_structured_found = False
            for pat in _EDUCATION_MAJOR_INSTITUTION_PATTERNS:
                m = pat.search(clause)
                if m:
                    major_val = _format_major_label(m.group(1))
                    inst_val = _clean_phrase(m.group(2), max_len=80)
                    if len(major_val) >= 3:
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.EDUCATION.value,
                                memory_key="education.major",
                                memory_value=major_val,
                                confidence=0.88,
                                importance=0.76,
                                source_request_id=source_request_id,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        edu_structured_found = True
                    if len(inst_val) >= 2:
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.EDUCATION.value,
                                memory_key="education.institution",
                                memory_value=inst_val,
                                confidence=0.88,
                                importance=0.78,
                                source_request_id=source_request_id,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        edu_structured_found = True
                    if edu_structured_found:
                        break

            if not edu_structured_found:
                for pat in _EDUCATION_MAJOR_ONLY_PATTERNS:
                    m = pat.search(clause)
                    if m:
                        major_val = _format_major_label(m.group(1))
                        if len(major_val) >= 3:
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.EDUCATION.value,
                                    memory_key="education.major",
                                    memory_value=major_val,
                                    confidence=0.86,
                                    importance=0.75,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            edu_structured_found = True
                            break

            if not edu_structured_found:
                for pat in _EDUCATION_INSTITUTION_ONLY_PATTERNS:
                    m = pat.search(clause)
                    if m:
                        inst_val = _clean_phrase(m.group(1), max_len=80)
                        if len(inst_val) >= 2:
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.EDUCATION.value,
                                    memory_key="education.institution",
                                    memory_value=inst_val,
                                    confidence=0.86,
                                    importance=0.76,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            edu_structured_found = True
                            break

            if not edu_structured_found:
                for pat in _EDUCATION_PATTERNS:
                    m = pat.search(clause)
                    if m:
                        edu = _clean_phrase(m.group(1), max_len=120)
                        if len(edu) >= 3:
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.EDUCATION.value,
                                    memory_key="education.current",
                                    memory_value=edu,
                                    confidence=0.84,
                                    importance=0.72,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            break

            # 4. Work
            for pat in _WORK_PATTERNS:
                m = pat.search(clause)
                if m:
                    work = _clean_phrase(m.group(1), max_len=120)
                    if len(work) >= 3:
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.WORK.value,
                                memory_key="work.role",
                                memory_value=work,
                                confidence=0.86,
                                importance=0.76,
                                source_request_id=source_request_id,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        break

            # 5. Ongoing Projects
            for pat in _PROJECT_PATTERNS:
                m = pat.search(clause)
                if m:
                    proj = _clean_phrase(m.group(1), max_len=140)
                    if len(proj) >= 4:
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.PROJECT.value,
                                memory_key=_slug_key("project", proj),
                                memory_value=proj,
                                confidence=0.86,
                                importance=0.82,
                                source_request_id=source_request_id,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        break

            # 6. Goals
            for pat in _GOAL_PATTERNS:
                m = pat.search(clause)
                if m:
                    goal = _clean_phrase(m.group(1), max_len=140)
                    if len(goal) >= 5:
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.GOAL.value,
                                memory_key=_slug_key("goal", goal),
                                memory_value=goal,
                                confidence=0.82,
                                importance=0.80,
                                source_request_id=source_request_id,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        break

            # 7. Communication Preferences
            for pref_key, pat, template in _PREFERENCE_PATTERNS:
                m = pat.search(clause)
                if m:
                    if "{val}" in template and m.lastindex and m.lastindex >= 1:
                        raw_val = _clean_phrase(m.group(1), max_len=90)
                        if len(raw_val) < 3:
                            continue
                        val_text = template.format(val=raw_val)
                    else:
                        val_text = template
                    _add(
                        MemoryCandidate(
                            category=MemoryCategory.PREFERENCE.value,
                            memory_key=pref_key,
                            memory_value=val_text,
                            confidence=0.88,
                            importance=0.85,
                            source_request_id=source_request_id,
                            extraction_method="rule_structured",
                            source_utterance=text,
                        )
                    )

            # 8. Routines
            for pat in _ROUTINE_PATTERNS:
                m = pat.search(clause)
                if m:
                    if m.lastindex and m.lastindex >= 2:
                        time_hint = _clean_phrase(m.group(1), max_len=24)
                        activity = _clean_phrase(m.group(2), max_len=110)
                        routine_val = f"Setiap {time_hint}: {activity}"
                    else:
                        routine_val = _clean_phrase(m.group(1), max_len=120)
                    if len(routine_val) >= 6:
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.ROUTINE.value,
                                memory_key=_slug_key("routine", routine_val),
                                memory_value=routine_val,
                                confidence=0.80,
                                importance=0.65,
                                source_request_id=source_request_id,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        break

            # 9. Temporary context / commitments with explicit expiration
            for pat, default_days in _TEMPORARY_COMMITMENT_PATTERNS:
                m = pat.search(clause)
                if m:
                    if m.lastindex and m.lastindex >= 2:
                        part1 = _clean_phrase(m.group(1), max_len=90)
                        part2 = _clean_phrase(m.group(2), max_len=100)
                        temp_val = f"{part1}: {part2}"
                    else:
                        temp_val = _clean_phrase(m.group(1), max_len=120)
                    if len(temp_val) >= 6:
                        configured_days = self._manager.get_temp_expiry_days()
                        effective_days = min(configured_days, default_days)
                        exp_iso = (now_dt + timedelta(days=effective_days)).isoformat(
                            timespec="microseconds"
                        )
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.TEMPORARY_CONTEXT.value,
                                memory_key=_slug_key("temp", temp_val),
                                memory_value=temp_val,
                                confidence=0.80,
                                importance=0.74,
                                source_request_id=source_request_id,
                                expires_at=exp_iso,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        break

        # Optional local LLM-assisted structured extraction (same sequential model only)
        if self._llm_extract_fn is not None and not candidates:
            llm_cands = self._extract_via_optional_llm(
                text, source_request_id=source_request_id, now_dt=now_dt
            )
            for cand in llm_cands:
                _add(cand)

        return candidates

    def _extract_via_optional_llm(
        self,
        user_message: str,
        *,
        source_request_id: Optional[str],
        now_dt: datetime,
    ) -> list[MemoryCandidate]:
        """Parse strict JSON candidates from an optional sequential local LLM hook."""
        if self._llm_extract_fn is None:
            return []
        try:
            raw_json = self._llm_extract_fn(user_message)
        except Exception as exc:
            logger.warning("Optional local LLM memory extraction skipped: %s", exc)
            return []

        if not raw_json or not raw_json.strip():
            return []

        # Extract JSON array/object defensively
        match = re.search(r"(\[.*\]|\{.*\})", raw_json, re.DOTALL)
        if not match:
            return []
        try:
            parsed = json.loads(match.group(1))
        except json.JSONDecodeError:
            return []

        entries = parsed.get("memories", []) if isinstance(parsed, dict) else parsed
        if not isinstance(entries, list):
            return []

        results: list[MemoryCandidate] = []
        msg_lower = user_message.lower()
        for item in entries[:4]:
            if not isinstance(item, dict):
                continue
            cat = str(item.get("category", "")).strip().lower()
            key = str(item.get("memory_key", "")).strip().lower()
            val = _clean_phrase(str(item.get("memory_value", "")), max_len=160)
            try:
                conf = float(item.get("confidence", 0.0))
                imp = float(item.get("importance", 0.5))
            except (TypeError, ValueError):
                continue
            if not val or not key:
                continue

            # Groundedness guard: require at least one content token from value in user_message
            val_tokens = [t for t in re.findall(r"[a-z0-9]{3,}", val.lower())]
            if val_tokens and not any(tok in msg_lower for tok in val_tokens):
                continue

            expires_at: Optional[str] = None
            if cat == MemoryCategory.TEMPORARY_CONTEXT.value:
                days = int(item.get("expiry_days", self._manager.get_temp_expiry_days()))
                days = max(1, min(30, days))
                expires_at = (now_dt + timedelta(days=days)).isoformat(
                    timespec="microseconds"
                )

            results.append(
                MemoryCandidate(
                    category=cat,
                    memory_key=key,
                    memory_value=val,
                    confidence=conf,
                    importance=imp,
                    source_request_id=source_request_id,
                    expires_at=expires_at,
                    extraction_method="local_llm_structured",
                    source_utterance=user_message,
                )
            )
        return results

    def process_turn(
        self,
        *,
        user_message: str,
        assistant_response: Optional[str] = None,
        source_request_id: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> ExtractionBatchResult:
        """Process a completed user turn safely, enforcing pause state and MemoryPolicy.

        Never raises exceptions that could break normal chat inference.
        """
        _ = assistant_response  # Only extract from explicit user statements, never assistant hallucinations
        start_ts = time.perf_counter()

        try:
            if not self._manager.is_auto_memory_enabled():
                elapsed = (time.perf_counter() - start_ts) * 1000.0
                self._manager.log_extraction_event(
                    source_request_id=source_request_id,
                    extraction_method="rule_structured",
                    status="skipped_paused",
                    latency_ms=elapsed,
                )
                return ExtractionBatchResult(
                    source_request_id=source_request_id,
                    status="skipped_paused",
                    latency_ms=round(elapsed, 2),
                )

            # Fast pre-gate on prohibited utterance content (credentials/clinical/trauma)
            pre_violation = self._policy.contains_sensitive_or_prohibited_content(
                user_message
            )
            if pre_violation is not None:
                elapsed = (time.perf_counter() - start_ts) * 1000.0
                self._manager.log_extraction_event(
                    source_request_id=source_request_id,
                    extraction_method="rule_structured",
                    status="completed",
                    candidates_found=1,
                    rejected_policy_count=1,
                    latency_ms=elapsed,
                )
                return ExtractionBatchResult(
                    source_request_id=source_request_id,
                    status="completed",
                    candidates_found=1,
                    rejected_policy_count=1,
                    latency_ms=round(elapsed, 2),
                )

            candidates = self.extract_candidates(
                user_message,
                source_request_id=source_request_id,
                now_utc=now_utc,
            )

            if not candidates:
                elapsed = (time.perf_counter() - start_ts) * 1000.0
                self._manager.log_extraction_event(
                    source_request_id=source_request_id,
                    extraction_method="rule_structured",
                    status="no_candidates",
                    candidates_found=0,
                    latency_ms=elapsed,
                )
                return ExtractionBatchResult(
                    source_request_id=source_request_id,
                    status="no_candidates",
                    candidates_found=0,
                    latency_ms=round(elapsed, 2),
                )

            saved: list[MemorySaveOutcome] = []
            updated: list[MemorySaveOutcome] = []
            duplicates = 0
            rejected_policy = 0
            rejected_low_conf = 0
            method_used = candidates[0].extraction_method

            for cand in candidates:
                outcome = self._manager.save_candidate(cand, now_utc=now_utc)
                if outcome.action == "created":
                    saved.append(outcome)
                elif outcome.action == "updated":
                    updated.append(outcome)
                elif outcome.action == "duplicate":
                    duplicates += 1
                elif outcome.action == "rejected_low_confidence":
                    rejected_low_conf += 1
                else:
                    rejected_policy += 1

            elapsed = (time.perf_counter() - start_ts) * 1000.0
            self._manager.log_extraction_event(
                source_request_id=source_request_id,
                extraction_method=method_used,
                status="completed",
                candidates_found=len(candidates),
                saved_count=len(saved),
                updated_count=len(updated),
                duplicate_count=duplicates,
                rejected_policy_count=rejected_policy,
                rejected_low_confidence_count=rejected_low_conf,
                latency_ms=elapsed,
            )
            return ExtractionBatchResult(
                source_request_id=source_request_id,
                status="completed",
                saved_items=tuple(saved),
                updated_items=tuple(updated),
                duplicate_count=duplicates,
                rejected_policy_count=rejected_policy,
                rejected_low_confidence_count=rejected_low_conf,
                candidates_found=len(candidates),
                latency_ms=round(elapsed, 2),
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - start_ts) * 1000.0
            logger.warning("Memory extraction failed safely (%s): %s", type(exc).__name__, exc)
            try:
                self._manager.log_extraction_event(
                    source_request_id=source_request_id,
                    extraction_method="rule_structured",
                    status="error",
                    latency_ms=elapsed,
                    error_type=type(exc).__name__,
                )
            except Exception:
                pass
            return ExtractionBatchResult(
                source_request_id=source_request_id,
                status="error",
                latency_ms=round(elapsed, 2),
                error_type=type(exc).__name__,
            )
