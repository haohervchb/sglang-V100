"""Zero-dependency TMLv0 reasoning & message parser for ThinkingMachines Inkling / Inkling-2."""

from __future__ import annotations

import json
import re
from typing import List, Tuple

from sglang.srt.parser.reasoning_parser import BaseReasoningFormatDetector, StreamingParseResult

_MSG_MODEL = "<|message_model|>"
_CONTENT_THINKING = "<|content_thinking|>"
_CONTENT_TEXT = "<|content_text|>"
_CONTENT_TOOL_JSON = "<|content_invoke_tool_json|>"
_END_MSG = "<|end_message|>"
_END_SAMPLING = "<|content_model_end_sampling|>"

_SPECIAL_PREFIXES = (
    _MSG_MODEL,
    _CONTENT_THINKING,
    _CONTENT_TEXT,
    _CONTENT_TOOL_JSON,
    _END_MSG,
    _END_SAMPLING,
)

_BLOCK_RE = re.compile(
    r"<\|message_model\|>([^<]*)<\|(content_thinking|content_text|content_invoke_tool_json)\|>(.*?)(?:<\|end_message\|>|$)",
    re.DOTALL,
)


def _hold_partial_special(text: str) -> Tuple[str, str]:
    if not text:
        return "", ""
    idx = text.rfind("<|")
    if idx == -1:
        if text.endswith("<"):
            return text[:-1], "<"
        return text, ""
    tail = text[idx:]
    if "|>" in tail:
        return text, ""
    for sp in _SPECIAL_PREFIXES:
        if sp.startswith(tail):
            return text[:idx], tail
    return text, ""


class InklingReasoningDetector(BaseReasoningFormatDetector):
    """Extracts <|content_thinking|> blocks while preserving <|content_invoke_tool_json|> for tool parsing."""

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False, **kwargs):
        super().__init__(
            think_start_token=_CONTENT_THINKING,
            think_end_token=_END_MSG,
            force_reasoning=force_reasoning,
            stream_reasoning=stream_reasoning,
            **kwargs,
        )
        self._buf = ""
        self._mode = "header"  # header | thinking | text | tool

    def detect_and_parse(self, text: str) -> Tuple[str, str]:
        cleaned = text.replace(_END_SAMPLING, "")
        if _MSG_MODEL not in cleaned and _CONTENT_THINKING not in cleaned and _CONTENT_TEXT not in cleaned:
            return StreamingParseResult(normal_text=cleaned, reasoning_text="")
        reasoning_parts: List[str] = []
        normal_parts: List[str] = []
        pos = 0
        for m in _BLOCK_RE.finditer(cleaned):
            if m.start() > pos:
                extra = cleaned[pos : m.start()].replace(_END_MSG, "")
                if extra:
                    normal_parts.append(extra)
            author, kind, body = m.group(1), m.group(2), m.group(3)
            if kind == "content_thinking":
                reasoning_parts.append(body)
            elif kind == "content_text":
                normal_parts.append(body)
            elif kind == "content_invoke_tool_json":
                # Keep full TMLv0 tool block intact so Inkling2Detector can parse it!
                normal_parts.append(
                    f"{_MSG_MODEL}{author}{_CONTENT_TOOL_JSON}{body}{_END_MSG}"
                )
            pos = m.end()
        if pos < len(cleaned):
            rem = cleaned[pos:].replace(_MSG_MODEL, "").replace(_CONTENT_TEXT, "").replace(_END_MSG, "")
            if rem:
                normal_parts.append(rem)
        return StreamingParseResult(normal_text="".join(normal_parts), reasoning_text="".join(reasoning_parts))

    def parse_streaming_increment(self, new_text: str) -> Tuple[str, str]:
        self._buf = (self._buf + new_text).replace(_END_SAMPLING, "")
        reasoning_out: List[str] = []
        normal_out: List[str] = []

        while self._buf:
            if self._mode == "header":
                if self._buf.startswith(_MSG_MODEL):
                    # Wait until we see the content kind marker
                    k_idx = -1
                    k_tok = ""
                    for cand in (_CONTENT_THINKING, _CONTENT_TEXT, _CONTENT_TOOL_JSON):
                        p = self._buf.find(cand)
                        if p != -1 and (k_idx == -1 or p < k_idx):
                            k_idx = p
                            k_tok = cand
                    if k_idx == -1:
                        # Still accumulating header / author
                        if len(self._buf) > 128 and "<|" not in self._buf[len(_MSG_MODEL):]:
                            # Unframed text fallback
                            self._buf = self._buf[len(_MSG_MODEL):]
                            self._mode = "text"
                            continue
                        break
                    header_prefix = self._buf[: k_idx + len(k_tok)]
                    self._buf = self._buf[k_idx + len(k_tok) :]
                    if k_tok == _CONTENT_THINKING:
                        self._mode = "thinking"
                    elif k_tok == _CONTENT_TEXT:
                        self._mode = "text"
                    else:
                        normal_out.append(header_prefix)
                        self._mode = "tool"
                elif self._buf.startswith("<"):
                    safe, hold = _hold_partial_special(self._buf)
                    if hold:
                        break
                    self._mode = "text"
                else:
                    self._mode = "text"
            else:
                end_pos = self._buf.find(_END_MSG)
                if end_pos != -1:
                    chunk = self._buf[:end_pos]
                    self._buf = self._buf[end_pos + len(_END_MSG) :]
                    if self._mode == "thinking":
                        reasoning_out.append(chunk)
                    elif self._mode == "text":
                        normal_out.append(chunk)
                    else:
                        normal_out.append(chunk + _END_MSG)
                    self._mode = "header"
                else:
                    safe, hold = _hold_partial_special(self._buf)
                    if not safe:
                        break
                    self._buf = hold
                    if self._mode == "thinking":
                        if self.stream_reasoning:
                            reasoning_out.append(safe)
                        else:
                            self._buf = safe + self._buf
                            break
                    else:
                        normal_out.append(safe)
                    if hold:
                        break
        return StreamingParseResult(normal_text="".join(normal_out).replace(_END_SAMPLING, ""), reasoning_text="".join(reasoning_out).replace(_END_SAMPLING, ""))
