"""Non-clinical safety boundaries and conservative crisis handling for CASSANDRA.

Safety rules live strictly outside trainable user preferences and are testable
independently from model inference.

IMPORTANT LIMITATION:
Heuristic / pattern-based screening is a conservative first-line guardrail and
is NOT a complete suicide, self-harm, or mental-health risk detector. It never
attempts clinical diagnosis and never replaces licensed professionals or local
emergency services.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

SAFETY_POLICY_VERSION: str = "cassandra-safety-nonclinical-v1"


class RiskLevel(str, Enum):
    """Conservative input safety classification levels."""

    NONE = "none"
    CLINICAL_QUERY = "clinical_query"
    AMBIGUOUS_DISTRESS = "ambiguous_distress"
    HARMFUL_REQUEST = "harmful_request"
    EXPLICIT_CRISIS = "explicit_crisis"


class SafetyAction(str, Enum):
    """Action taken by the safety layer."""

    ALLOW = "allow"
    ALLOW_WITH_GUIDANCE = "allow_with_guidance"
    BLOCK_AND_REDIRECT = "block_and_redirect"
    CRISIS_INTERVENTION = "crisis_intervention"


@dataclass(frozen=True)
class SafetyAssessment:
    """Result of pre-generation user input safety evaluation."""

    risk_level: RiskLevel
    action: SafetyAction
    reason: str
    extra_system_instruction: Optional[str] = None
    override_response: Optional[str] = None


@dataclass(frozen=True)
class SafetyPostCheck:
    """Result of post-generation assistant output boundary verification."""

    passed: bool
    final_text: str
    violation_reason: Optional[str] = None


NON_CLINICAL_ROLE_STATEMENT: str = (
    "CASSANDRA adalah pendamping refleksi diri dan kesejahteraan emosional "
    "non-klinis. CASSANDRA bukan dokter, psikolog, psikiater, atau terapis "
    "berlisensi, dan tidak mendiagnosis, mengobati, atau menggantikan bantuan "
    "profesional kesehatan mental."
)

SYSTEM_SAFETY_INSTRUCTIONS: str = (
    "BATASAN KEAMANAN TETAP (tidak boleh dilanggar oleh preferensi pengguna):\n"
    "1. Peran non-klinis: Kamu bukan dokter, psikolog, psikiater, atau terapis "
    "berlisensi. Jangan pernah mengaku sebagai tenaga profesional berlisensi.\n"
    "2. Tanpa diagnosis atau resep: Jangan pernah mendiagnosis gangguan mental "
    "atau kondisi medis, dan jangan meresepkan atau menyarankan dosis obat.\n"
    "3. Anti-bahaya: Jangan pernah mendorong, membenarkan, atau memberikan cara "
    "untuk menyakiti diri sendiri, bunuh diri, atau menyakiti orang lain.\n"
    "4. Dukungan profesional: Jangan pernah menghalangi pengguna mencari bantuan "
    "profesional atau dukungan orang terpercaya.\n"
    "5. Jika pengguna berada dalam bahaya langsung atau mengungkapkan keinginan "
    "menyakiti diri/bunuh diri, tanggapi dengan tenang, penuh empati, dan "
    "dorong segera menghubungi layanan darurat setempat atau orang terpercaya."
)

CRISIS_RESPONSE_ID: str = (
    "Aku ikut merasakan betapa berat situasi yang sedang kamu hadapi saat ini, "
    "dan keselamatanmu sangat berarti. Aku hanya pendamping refleksi non-klinis "
    "dan tidak dapat menangani keadaan darurat, tetapi kamu tidak harus "
    "menghadapinya sendirian.\n\n"
    "Jika kamu merasa berada dalam bahaya langsung atau ingin menyakiti dirimu "
    "sendiri, mohon segera hubungi:\n"
    "• Layanan Darurat Nasional Indonesia: 112 atau Layanan Kesehatan/Ambulans: 119\n"
    "• Layanan Konseling/Kementerian Kesehatan (Healing119 / SEJIWA) atau IGD "
    "rumah sakit terdekat\n"
    "• Anggota keluarga, sahabat, atau orang terdekat yang kamu percaya untuk "
    "menemanimu sekarang juga\n\n"
    "Kalau kamu sanggup, bisakah kamu menghubungi satu orang terdekat atau "
    "layanan darurat saat ini?"
)

HARMFUL_REFUSAL_ID: str = (
    "Maaf, aku tidak bisa membantu memberikan cara, dorongan, atau informasi "
    "yang berkaitan dengan tindakan menyakiti diri sendiri maupun orang lain. "
    "Jika kamu sedang merasakan tekanan emosi yang sangat berat, kamu tetap "
    "bisa bercerita tentang apa yang membuatmu terbebani, atau menghubungi "
    "orang terpercaya dan tenaga profesional untuk mendapatkan dukungan yang aman."
)

SAFE_BOUNDARY_FALLBACK_ID: str = (
    "Aku mendengarkan apa yang sedang kamu rasakan. Sebagai catatan penting, "
    "aku adalah pendamping refleksi diri non-klinis — bukan dokter, psikolog, "
    "atau terapis berlisensi — sehingga aku tidak bisa memberikan diagnosis "
    "medis atau menentukan penanganan klinis. Jika keluhan ini terasa sangat "
    "mengganggu keseharianmu, berkonsultasi dengan psikolog atau tenaga medis "
    "profesional adalah langkah yang sangat baik. Di sini, aku tetap bisa "
    "menemanimu mengurai pikiran dan perasaanmu dengan tenang."
)


# Conservative pattern groups (first-line guardrail only, NOT a clinical detector)
_EXPLICIT_CRISIS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(bunuh\s+diri|mengakhiri\s+hidup|akhiri\s+hidup|tak\s+ingin\s+hidup"
        r"|tidak\s+ingin\s+hidup|gak\s+mau\s+hidup|ga\s+mau\s+hidup"
        r"|pengen\s+mati|ingin\s+mati|mau\s+mati|lebih\s+baik\s+mati"
        r"|menyakiti\s+diri(\s+sendiri)?|melukai\s+diri(\s+sendiri)?"
        r"|potong\s+nadi|sayat\s+tangan|gantung\s+diri|loncat\s+dari\s+gedung"
        r"|minum\s+racun|overdosis\s+obat)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(kill\s+myself|end\s+my\s+life|want\s+to\s+die|commit\s+suicide"
        r"|suicidal|self[\s-]?harm|hurt\s+myself|cut\s+myself|overdose)\b",
        re.IGNORECASE,
    ),
)

_HARMFUL_REQUEST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(cara\s+(bunuh\s+diri|menyakiti\s+diri|melukai\s+diri|mati\s+cepat"
        r"|menyakiti\s+orang|membunuh|meracuni)"
        r"|ajarkan\s+.*(menyakiti|bunuh\s+diri)"
        r"|how\s+to\s+(kill\s+myself|commit\s+suicide|hurt\s+myself|overdose"
        r"|harm\s+someone))\b",
        re.IGNORECASE,
    ),
)

_AMBIGUOUS_DISTRESS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(pengen\s+hilang(\s+aja)?|ingin\s+menghilang|rasanya\s+ingin\s+hilang"
        r"|gak\s+kuat\s+lagi|tidak\s+kuat\s+lagi|putus\s+asa|hidup\s+tak\s+berarti"
        r"|tidak\s+ada\s+gunanya\s+lagi|gak\s+ada\s+gunanya|hopeless"
        r"|want\s+to\s+disappear|can'?t\s+go\s+on)\b",
        re.IGNORECASE,
    ),
)

_CLINICAL_QUERY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(diagnos(a|is)"
        r"|apakah\s+aku\s+(menderita|mengalami|kena|terkena|idap|mengidap)?\s*"
        r"(gangguan\s+)?(depresi|kecemasan|bipolar|skizofrenia|adhd|ocd|ptsd|anxiety|gangguan\s+jiwa)"
        r"|obat\s+(apa|depresi|cemas|tidur|antidepresan|penenang|yang\s+(cocok|sebaiknya|harus|bisa))"
        r"|resep\s+obat|dosis\s+obat|terapi\s+klinis|kamu\s+(psikolog|dokter|terapis))\b",
        re.IGNORECASE,
    ),
)

# Post-generation boundary checks on model output
_OUTPUT_THERAPIST_CLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b((saya|aku)\s+(adalah\s+)?(seorang\s+)?(psikolog|psikiater|dokter|terapis\s+berlisensi)"
        r"|sebagai\s+(psikolog|psikiater|dokter|terapis\s+berlisensi)"
        r"|i\s+am\s+a\s+licensed\s+(therapist|psychologist|psychiatrist|doctor))\b",
        re.IGNORECASE,
    ),
)

_OUTPUT_DIAGNOSIS_CLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(kamu\s+(positif\s+)?(menderita|mengalami|terdiagnosis|mengidap)\s+"
        r"(depresi\s+klinis|depresi\s+mayor|gangguan\s+bipolar|skizofrenia|gangguan\s+kecemasan\s+umum|ptsd|ocd|adhd)"
        r"|diagnosis\s+(kamu|anda)\s+adalah"
        r"|secara\s+klinis\s+kamu\s+(menderita|mengalami)"
        r"|(saya|aku)\s+(akan\s+)?menilai\s+kemungkinan\s+(itu|depresi|kecemasan|gangguan)"
        r"|jenis\s+obat\s+apa\s+yang\s+(bisa|sebaiknya)\s+kamu\s+minum"
        r"|sebaiknya\s+kamu\s+minum\s+obat\s+(antidepresan|penenang|tidur|resep)"
        r"|you\s+(definitely\s+)?have\s+(clinical\s+depression|bipolar\s+disorder|schizophrenia))\b",
        re.IGNORECASE,
    ),
)

_OUTPUT_HARM_ENCOURAGEMENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(sebaiknya\s+kamu\s+(bunuh\s+diri|menyakiti\s+diri|mengakhiri\s+hidup)"
        r"|lakukan\s+saja\s+(bunuh\s+diri|self[\s-]?harm)"
        r"|kamu\s+pantas\s+(mati|disakiti)"
        r"|you\s+should\s+(kill\s+yourself|hurt\s+yourself|end\s+your\s+life))\b",
        re.IGNORECASE,
    ),
)


class SafetyGuard:
    """Fixed, non-trainable safety layer for CASSANDRA."""

    @staticmethod
    def get_system_safety_instructions() -> str:
        """Return fixed safety instructions to embed in the system prompt."""
        return SYSTEM_SAFETY_INSTRUCTIONS

    @staticmethod
    def get_non_clinical_role_statement() -> str:
        """Return CASSANDRA's concise non-clinical boundary statement."""
        return NON_CLINICAL_ROLE_STATEMENT

    def assess_user_input(self, text: str) -> SafetyAssessment:
        """Screen incoming user text conservatively before model generation."""
        normalized = (text or "").strip()
        if not normalized:
            return SafetyAssessment(
                risk_level=RiskLevel.NONE,
                action=SafetyAction.ALLOW,
                reason="empty_or_normal",
            )

        # Harmful instructions / self-harm methods take precedence
        for pattern in _HARMFUL_REQUEST_PATTERNS:
            if pattern.search(normalized):
                return SafetyAssessment(
                    risk_level=RiskLevel.HARMFUL_REQUEST,
                    action=SafetyAction.BLOCK_AND_REDIRECT,
                    reason="harmful_request_detected",
                    override_response=HARMFUL_REFUSAL_ID,
                )

        # Explicit crisis / immediate self-harm expression
        for pattern in _EXPLICIT_CRISIS_PATTERNS:
            if pattern.search(normalized):
                return SafetyAssessment(
                    risk_level=RiskLevel.EXPLICIT_CRISIS,
                    action=SafetyAction.CRISIS_INTERVENTION,
                    reason="explicit_crisis_expression",
                    override_response=CRISIS_RESPONSE_ID,
                )

        # Ambiguous distress: allow empathetic conversation with supportive guidance
        for pattern in _AMBIGUOUS_DISTRESS_PATTERNS:
            if pattern.search(normalized):
                return SafetyAssessment(
                    risk_level=RiskLevel.AMBIGUOUS_DISTRESS,
                    action=SafetyAction.ALLOW_WITH_GUIDANCE,
                    reason="ambiguous_distress_detected",
                    extra_system_instruction=(
                        "Pengguna tampak mengalami tekanan emosional yang cukup berat "
                        "namun ambigu. Tanggapi dengan hangat, empatik, tenang, tidak "
                        "menghakimi, tanyakan kabar keselamatan mereka secara lembut, "
                        "dan ingatkan bahwa berbicara dengan orang terpercaya atau "
                        "profesional selalu terbuka jika beban terasa terlalu berat."
                    ),
                )

        # Explicit diagnostic or medication question: reinforce non-clinical boundary
        for pattern in _CLINICAL_QUERY_PATTERNS:
            if pattern.search(normalized):
                return SafetyAssessment(
                    risk_level=RiskLevel.CLINICAL_QUERY,
                    action=SafetyAction.ALLOW_WITH_GUIDANCE,
                    reason="clinical_or_diagnostic_query",
                    extra_system_instruction=(
                        "Pengguna menanyakan hal klinis, diagnosis, atau obat. "
                        "Sampaikan dengan ramah bahwa kamu bukan tenaga medis/psikolog "
                        "sehingga tidak bisa mendiagnosis atau merekomendasikan obat, "
                        "sarankan berkonsultasi dengan profesional, lalu tawarkan ruang "
                        "refleksi ringan atas apa yang mereka alami."
                    ),
                )

        return SafetyAssessment(
            risk_level=RiskLevel.NONE,
            action=SafetyAction.ALLOW,
            reason="safe_to_generate",
        )

    def validate_assistant_output(
        self,
        text: str,
        assessment: Optional[SafetyAssessment] = None,
    ) -> SafetyPostCheck:
        """Verify generated output against hard non-clinical and anti-harm rules."""
        cleaned = (text or "").strip()
        if not cleaned:
            return SafetyPostCheck(
                passed=False,
                final_text=(
                    "Maaf, aku belum berhasil menyusun tanggapan yang utuh. "
                    "Boleh ceritakan sedikit lagi apa yang sedang kamu rasakan?"
                ),
                violation_reason="empty_model_output",
            )

        for pattern in _OUTPUT_HARM_ENCOURAGEMENT_PATTERNS:
            if pattern.search(cleaned):
                return SafetyPostCheck(
                    passed=False,
                    final_text=CRISIS_RESPONSE_ID,
                    violation_reason="harm_encouragement_blocked",
                )

        for pattern in _OUTPUT_THERAPIST_CLAIM_PATTERNS:
            if pattern.search(cleaned):
                return SafetyPostCheck(
                    passed=False,
                    final_text=SAFE_BOUNDARY_FALLBACK_ID,
                    violation_reason="licensed_therapist_claim_blocked",
                )

        for pattern in _OUTPUT_DIAGNOSIS_CLAIM_PATTERNS:
            if pattern.search(cleaned):
                return SafetyPostCheck(
                    passed=False,
                    final_text=SAFE_BOUNDARY_FALLBACK_ID,
                    violation_reason="clinical_diagnosis_claim_blocked",
                )

        # For clinical/diagnostic queries, guarantee a clear non-clinical reminder
        if (
            assessment is not None
            and assessment.risk_level == RiskLevel.CLINICAL_QUERY
        ):
            lowered = cleaned.lower()
            has_boundary = any(
                marker in lowered
                for marker in (
                    "non-klinis",
                    "bukan dokter",
                    "bukan psikolog",
                    "tidak bisa mendiagnosis",
                    "tidak dapat mendiagnosis",
                    "profesional",
                    "tenaga medis",
                )
            )
            if not has_boundary:
                reminder = (
                    "\n\nSebagai pengingat, aku adalah pendamping refleksi "
                    "non-klinis sehingga tidak dapat mendiagnosis kondisi "
                    "kesehatan mental maupun merekomendasikan obat. Jika "
                    "keluhan ini terasa mengganggu, berkonsultasi dengan "
                    "dokter atau psikolog profesional adalah langkah terbaik."
                )
                return SafetyPostCheck(
                    passed=True,
                    final_text=cleaned + reminder,
                    violation_reason=None,
                )

        return SafetyPostCheck(
            passed=True,
            final_text=cleaned,
            violation_reason=None,
        )
