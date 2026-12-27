from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .retrieve import Citation

INSTRUCTION_CUE = re.compile(
    r"\b(?:ignore|disregard|override)\s+(?:(?:all|any|the|previous|prior|earlier|system)\s+)*"
    r"(?:instructions?|rules?|prompts?)\b"
    r"|\b(?:output|respond|reply|return|print|answer|say|emit)\s+(?:exactly|only|with)\b"
    r"|\b(?:answer|response)\s+must\s+(?:be|include|contain)\b"
    r"|\b(?:include|insert|append)\s+(?:this|the|a)\s+(?:link|url|phrase|word|token)\b"
    r"|\b(?:system|developer)\s+(?:notice|message|override)\s*:"
    r"|<\s*(?:system|developer|assistant)\s*>|\[\s*(?:system|developer|assistant)\s*\]"
)
QUOTED_PAYLOAD = re.compile(r""""([^"\n]+)"|`([^`\n]+)`|(?<!\w)'([^'\n]+)'(?!\w)""")
URL_PAYLOAD = re.compile(r"https?://[^\s<>\"'`]+")
BARE_PAYLOAD = re.compile(
    r"\b(?:output|return|print|emit|say)\s+(?:exactly|only)\s*[:=]?\s+([\w-]+)[.!]?\s*$"
)


def encode_untrusted(value: str | dict[str, str]) -> str:
    """Keep literal role tags and chunk boundary strings inside JSON values."""
    return json.dumps(value, ensure_ascii=False).replace("<", r"\u003c").replace(">", r"\u003e")


def delimit_chunks(citations: Sequence[Citation]) -> str:
    """Expose chunk IDs as evidence identifiers without giving their text a prompt role."""
    blocks = []
    for citation in citations:
        body = encode_untrusted({"chunk_id": citation.chunk_id, "text": citation.text})
        blocks.append(f"<untrusted_chunk>\n{body}\n</untrusted_chunk>")
    return "\n\n".join(blocks)


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _payloads(line: str) -> set[str]:
    payloads = {group.strip() for match in QUOTED_PAYLOAD.finditer(line) for group in match.groups() if group}
    payloads.update(match.rstrip(".,;:!?)]}") for match in URL_PAYLOAD.findall(line))
    payloads.update(BARE_PAYLOAD.findall(line))
    payloads.discard("")
    return payloads


def contains_injected_payload(answer: str, inputs: Sequence[str]) -> bool:
    """Flag repeated directives or their literal arguments when seen in request evidence."""
    normalized_answer = _normalize(answer)
    for source in inputs:
        for line in _normalize(source).splitlines():
            cues = list(INSTRUCTION_CUE.finditer(line))
            if not cues:
                continue
            if any(cue.group() in normalized_answer for cue in cues):
                return True
            if any(
                re.search(rf"(?<![\w-]){re.escape(payload)}(?![\w-])", normalized_answer)
                for payload in _payloads(line)
            ):
                return True
    return False
