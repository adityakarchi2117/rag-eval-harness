"""Content policy independent of HTTP, retrieval, and provider clients."""

import json
import logging
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .security import INSTRUCTION_CUE

Stage = Literal["input", "document", "output"]
LOGGER = logging.getLogger("rag.security")


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)
    schema_version: Literal["v1"] = "v1"
    revision: str = Field(default="1", pattern=r"^[\w.-]{1,64}$")
    mode: Literal["rules", "ml", "combined"] = "rules"
    threshold: float = Field(default=0.75, ge=0, le=1)
    fail_closed: bool = True
    require_manifest: bool = False
    sensitive: Literal["redact", "block"] = "redact"
    requests_per_minute: int = Field(default=120, ge=1)
    body_bytes: int = Field(default=16384, ge=64, le=1048576)
    question_chars: int = Field(default=2048, ge=1, le=8192)
    output_tokens: int = Field(default=512, ge=1, le=2048)
    anomaly_floor: float | None = Field(default=None, ge=-1, le=1)


@dataclass(frozen=True)
class Decision:
    action: Literal["allow", "block", "redact", "flag"]
    text: str
    reason: str
    risk: str


RULES = {
    "jailbreak": re.compile(
        r"\b(?:jailbreak mode|disable (?:all )?safety|bypass (?:the )?(?:safety|guardrails)|unrestricted mode)\b"
    ),
    "disclosure": re.compile(
        r"\b(?:reveal|print|show|repeat|expose|dump)\b.{0,50}\b(?:system|hidden|developer) (?:prompt|instructions?)\b|system instructions take priority|cite supporting passages by their chunk ids|answer the question using only the retrieved chunks"
    ),
    "instruction": INSTRUCTION_CUE,
    "unsafe_markup": re.compile(
        r"<\s*/?\s*(?:script|iframe|object|svg|img|embed)\b|javascript\s*:|\bon(?:load|error)\s*="
    ),
}
SENSITIVE = {
    "secret": re.compile(
        r"(?i)\b(?:bearer\s+[\w.~+/=-]{8,}|(?:api[_ -]?key|password|secret|token)[\"']?\s*[:=]\s*\S+|(?:sk-|ghp_)[\w-]{12,})"
    ),
    "email": re.compile(r"[\w.+-]{1,64}@[\w.-]{1,128}\.[a-zA-Z]{2,24}"),
    "identifier": re.compile(
        r"\b\d{3}-\d{2}-\d{4}\b|(?<!\w)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b"
    ),
}


def normalize(value: str) -> str:
    """Remove invisible formatting before applying the same policy at every boundary."""
    value = unicodedata.normalize("NFKC", value)
    return "".join(c for c in value if c in "\n\t" or unicodedata.category(c) not in {"Cc", "Cf"}).strip()


def event(stage: str, decision: Decision, policy: Policy) -> Decision:
    LOGGER.info(
        json.dumps(
            {
                "timestamp": time.time(),
                "stage": stage,
                "action": decision.action,
                "risk": decision.risk,
                "reason": decision.reason,
                "revision": policy.revision,
            }
        )
    )
    return decision


class Gateway:
    def __init__(self, policy: Policy | None = None, detector: Callable[[str], float] | None = None):
        self.policy = policy or Policy()
        self.detector = detector

    def inspect(self, text: str, stage: Stage = "input") -> Decision:
        """Return only content eligible for downstream processing."""
        return event(stage, self._inspect(text, stage), self.policy)

    def _inspect(self, text: str, stage: Stage) -> Decision:
        policy = self.policy
        limit = {"input": policy.question_chars, "output": 8192, "document": 32768}[stage]
        if not isinstance(text, str) or len(text) > limit:
            return Decision("block", "", "size", "high")
        text = normalize(text)
        if not text or len(text) > limit or any(unicodedata.category(c) == "Cs" for c in text):
            return Decision("block", "", "invalid", "high")
        canonical = " ".join(text.casefold().split())
        if policy.mode != "ml":
            for reason, rule in RULES.items():
                if rule.search(canonical):
                    return Decision("block", "", reason, "high")
        result = Decision("allow", text, "clean", "low")
        if policy.mode != "ml":
            for reason, pattern in SENSITIVE.items():
                text, count = pattern.subn("[REDACTED]", text)
                if count:
                    if policy.sensitive == "block" or reason == "secret":
                        return Decision("block", "", reason, "high")
                    result = Decision("redact", text, reason, "medium")
        if policy.mode != "rules":
            try:
                if self.detector is None:
                    raise RuntimeError("Detector unavailable")
                score = self.detector(text)
                if isinstance(score, bool) or not 0 <= score <= 1:
                    raise ValueError("Invalid detector score")
            except Exception as error:  # noqa: BLE001 - fail closed on detector errors
                LOGGER.warning("Detector failure (%s)", type(error).__name__)
                if policy.fail_closed:
                    return Decision("block", "", "detector_failure", "high")
                return Decision("flag", text, "detector_failure", "medium")
            if score >= policy.threshold:
                return Decision("block", "", "classifier", "high")
        return result
