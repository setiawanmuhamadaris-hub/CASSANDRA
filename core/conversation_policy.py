"""Adaptive Conversation Policy ("Ask, Don't Assume") for CASSANDRA (M5.1).

Defines CASSANDRA's core behavioral rules for natural, non-assuming,
progressive Indonesian conversation, plus conservative post-generation
guardrails (question-budget enforcement and literal Markdown cleanup)
that keep replies warm and concise without replacing model generation.
"""

from __future__ import annotations

import re

CONVERSATION_POLICY_VERSION: str = "cassandra-aci-v1"

CONVERSATION_POLICY_INSTRUCTIONS_ID: str = (
    "Prinsip percakapan (Ask, don't assume. Listen before advising.):\n"
    "- Jawab dalam Bahasa Indonesia yang alami, hangat, jelas ejaannya, pakai sapaan sesuai gaya pengguna (default 'aku'/'kamu'), tanpa Markdown (*, **, #, `).\n"
    "- Hanya tanggapi fakta yang benar-benar ditulis pengguna; jangan menebak penyebab, perasaan tersembunyi, atau masalah yang tidak disebut.\n"
    "- Jangan bilang 'bertemu kembali' jika belum ada riwayat; jangan ulang perkenalan di tengah obrolan.\n"
    "- Dengarkan dulu; jangan memberi saran/ceramah kecuali diminta. Maksimal 1 pertanyaan terbuka, hindari gaya kuesioner dan klise.\n"
    "- Jangan mendiagnosis atau menilai kepribadian; hormati jika pengguna menolak topik, ganti topik, atau mengoreksi info.\n"
    "- Pakai memori hanya bila relevan; jangan mengarang, jangan ulang pertanyaan yang sudah dijawab pengguna."
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_FALSE_FAMILIARITY_FIRST_MEETING_RE = re.compile(
    r"\b(senang\s+bertemu\s+kembali|senang\s+ketemu\s+lagi|kembali\s+bertemu"
    r"|seperti\s+biasa\s+kita|seperti\s+yang\s+sudah\s+sering\s+kita\s+bahas"
    r"|nice\s+to\s+see\s+you\s+again|good\s+to\s+see\s+you\s+again)\b",
    re.IGNORECASE,
)


def count_questions(text: str) -> int:
    """Count question marks in an assistant reply."""
    return (text or "").count("?")


_RHETORICAL_TAG_Q_RE = re.compile(
    r"(,\s*(?:kan|bukan|ya|nggak|gak|sama\s+nggak|iya\s+kan|iya\s+nggak))\?",
    re.IGNORECASE,
)


def enforce_question_budget(text: str, max_questions: int) -> str:
    """Conservatively trim redundant stacked questions exceeding ``max_questions``.

    When ``max_questions >= 1`` and multiple question marks appear, leading
    rhetorical confirmation tags (e.g. ``", kan?"``, ``", bukan?"``) are
    neutralized to periods first so a genuine open question at the end is
    preserved instead of being trimmed. Never erases the entire response.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    limit = max(0, int(max_questions))
    if cleaned.count("?") <= limit:
        return cleaned

    if limit >= 1 and cleaned.count("?") > limit:
        # Neutralize rhetorical tags ("..., kan?" -> "..., kan.") first so real open questions win
        neutralized = _RHETORICAL_TAG_Q_RE.sub(r"\1.", cleaned)
        if neutralized.count("?") <= limit:
            return neutralized
        cleaned = neutralized

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    kept_paragraphs: list[str] = []
    questions_used = 0
    non_question_exists = False

    # First pass: detect if any non-question content exists so we never return empty
    for para in paragraphs:
        for sent in re.split(r"(?<=[.!?])\s+", para):
            s = sent.strip()
            if s and "?" not in s:
                non_question_exists = True
                break
        if non_question_exists:
            break

    # If max_questions == 0 and the entire reply is a single question, allow 1 rather than blanking
    effective_limit = 1 if (limit == 0 and not non_question_exists) else limit

    for para in paragraphs:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        kept_sents: list[str] = []
        for sent in sentences:
            if "?" in sent:
                if questions_used < effective_limit:
                    # Normalize rare multi-question-mark single sentence ("..? ..?") to 1
                    if sent.count("?") > 1:
                        first_q = sent.find("?")
                        sent = sent[: first_q + 1].strip()
                    kept_sents.append(sent)
                    questions_used += 1
                # Drop extra stacked questions cleanly
            else:
                kept_sents.append(sent)
        if kept_sents:
            kept_paragraphs.append(" ".join(kept_sents))

    result = "\n\n".join(kept_paragraphs).strip()
    return result or cleaned


def sanitize_first_meeting_claims(text: str, *, is_first_meeting: bool) -> str:
    """Replace accidental 'senang bertemu kembali' phrasing on verified first meetings."""
    cleaned = (text or "").strip()
    if not cleaned or not is_first_meeting:
        return cleaned
    if not _FALSE_FAMILIARITY_FIRST_MEETING_RE.search(cleaned):
        return cleaned
    replaced = re.sub(
        r"\bsenang\s+bertemu\s+kembali\b",
        "senang kenalan",
        cleaned,
        flags=re.IGNORECASE,
    )
    replaced = re.sub(
        r"\bsenang\s+ketemu\s+lagi\b",
        "senang kenalan",
        replaced,
        flags=re.IGNORECASE,
    )
    replaced = re.sub(
        r"\b(?:nice|good)\s+to\s+see\s+you\s+again\b",
        "nice to meet you",
        replaced,
        flags=re.IGNORECASE,
    )
    return replaced.strip()
