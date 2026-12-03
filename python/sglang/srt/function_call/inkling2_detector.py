from __future__ import annotations

import json
import logging
import re
from typing import List

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    StructureInfo,
    ToolCallItem,
     _GetInfoFunc,
)

logger = logging.getLogger(__name__)

_TOOL_START = "<|content_invoke_tool_json|>"
_END_MSG = "<|end_message|>"
_MSG_MODEL = "<|message_model|>"
_CONTENT_TEXT = "<|content_text|>"
_END_SAMPLING = "<|content_model_end_sampling|>"

_TOOL_BLOCK_RE = re.compile(
    r"(?:<\|message_model\|>([^<]*))?<\|content_invoke_tool_json\|>(.*?)(?:<\|end_message\|>|$)",
    re.DOTALL,
)
_TEXT_BLOCK_RE = re.compile(
    r"<\|message_model\|>[^<]*<\|content_text\|>(.*?)(?:<\|end_message\|>|$)",
    re.DOTALL,
)


class Inkling2Detector(BaseFormatDetector):
    """Tool-call detector for ThinkingMachines Inkling / Inkling-2 TMLv0 format."""

    def __init__(self):
        super().__init__()
        self.bot_token = _TOOL_START
        self.eot_token = _END_MSG
        self._stream_buf = ""

    def has_tool_call(self, text: str) -> bool:
        return _TOOL_START in text

    def _parse_tool_payload(self, author: str, body: str, tool_indices: dict[str, int], idx: int) -> List[ToolCallItem]:
        body = body.strip()
        if not body:
            return []
        parsed = json.loads(body)
        fn_name = ""
        args_obj = parsed
        if isinstance(parsed, dict) and "name" in parsed and "args" in parsed:
            fn_name = str(parsed["name"])
            args_obj = parsed["args"]
        elif author:
            fn_name = author.strip()
        if not fn_name or fn_name not in tool_indices:
            if not fn_name:
                return []
        return [
            ToolCallItem(
                tool_index=idx,
                name=fn_name,
                parameters=json.dumps(args_obj, ensure_ascii=False),
            )
        ]

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        cleaned = text.replace(_END_SAMPLING, "")
        if _TOOL_START not in cleaned:
            if _CONTENT_TEXT in cleaned:
                parts = [m.group(1) for m in _TEXT_BLOCK_RE.finditer(cleaned)]
                return StreamingParseResult(normal_text="".join(parts))
            return StreamingParseResult(
                normal_text=cleaned.replace(_MSG_MODEL, "").replace(_END_MSG, "")
            )

        tool_indices = self._get_tool_indices(tools)
        calls: List[ToolCallItem] = []
        normal_parts: List[str] = []
        pos = 0
        for m in _TOOL_BLOCK_RE.finditer(cleaned):
            prefix = cleaned[pos : m.start()]
            if prefix:
                if _CONTENT_TEXT in prefix:
                    normal_parts.extend(tm.group(1) for tm in _TEXT_BLOCK_RE.finditer(prefix))
                else:
                    stripped = prefix.replace(_MSG_MODEL, "").replace(_CONTENT_TEXT, "").replace(_END_MSG, "")
                    if stripped:
                        normal_parts.append(stripped)
            author = m.group(1) or ""
            body = m.group(2) or ""
            try:
                calls.extend(self._parse_tool_payload(author, body, tool_indices, len(calls)))
            except Exception as exc:
                logger.warning("Failed to parse Inkling2 tool payload %r: %s", body, exc)
            pos = m.end()

        if pos < len(cleaned):
            tail = cleaned[pos:]
            if _CONTENT_TEXT in tail:
                normal_parts.extend(tm.group(1) for tm in _TEXT_BLOCK_RE.finditer(tail))
            else:
                stripped = tail.replace(_MSG_MODEL, "").replace(_CONTENT_TEXT, "").replace(_END_MSG, "")
                if stripped:
                    normal_parts.append(stripped)

        return StreamingParseResult(normal_text="".join(normal_parts), calls=calls)

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        self._stream_buf = (self._stream_buf + new_text).replace(_END_SAMPLING, "")
        if _TOOL_START not in self._stream_buf:
            # Hold if partial <|message_model|>...<|content_invoke_tool_json|> may be forming
            if "<|" in self._stream_buf:
                last_tag = self._stream_buf.rfind("<|")
                if "|>" not in self._stream_buf[last_tag:] or self._stream_buf[last_tag:].startswith(_MSG_MODEL):
                    emit = self._stream_buf[:last_tag].replace(_CONTENT_TEXT, "").replace(_END_MSG, "").replace(_MSG_MODEL, "")
                    self._stream_buf = self._stream_buf[last_tag:]
                    return StreamingParseResult(normal_text=emit)
            emit = self._stream_buf.replace(_CONTENT_TEXT, "").replace(_END_MSG, "").replace(_MSG_MODEL, "")
            self._stream_buf = ""
            return StreamingParseResult(normal_text=emit)

        if _END_MSG not in self._stream_buf[self._stream_buf.find(_TOOL_START) :]:
            return StreamingParseResult()

        res = self.detect_and_parse(self._stream_buf, tools)
        self._stream_buf = ""
        self.current_tool_id += len(res.calls)
        for i, c in enumerate(res.calls):
            c.tool_index = self.current_tool_id - len(res.calls) + i
        return res

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin=f"{_MSG_MODEL}{name}{_TOOL_START}",
            end=_END_MSG,
            trigger=f"{_MSG_MODEL}{name}{_TOOL_START}",
        )
