from __future__ import annotations

import re

from pydantic import BaseModel

_PARAGRAPH_SPLIT_RE = re.compile(r"\n{2,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.;?!])\s+(?=[A-Z0-9(\[§])")


class TextChunk(BaseModel):
    """A legal-context-aware passage chunk extracted from a legal document."""

    chunk_index: int
    chunk_text: str
    char_start: int
    char_end: int


def _build_header(jurisdiction: str, citation: str, title: str, max_header_chars: int = 220) -> str:
    raw_header = f"[{jurisdiction} | {citation}] {title}".strip()
    if len(raw_header) > max_header_chars:
        raw_header = f"{raw_header[: max_header_chars - 3].rstrip()}..."
    return f"{raw_header}\n"


def _split_oversized_unit(text: str, base_offset: int, max_body_chars: int) -> list[tuple[int, int, str]]:
    """Split a single long paragraph into sentence-aligned or character-bounded slices."""
    if len(text) <= max_body_chars:
        return [(base_offset, base_offset + len(text), text)]

    units: list[tuple[int, int, str]] = []
    sentences = _SENTENCE_SPLIT_RE.split(text)
    cursor = 0
    current_parts: list[str] = []
    current_start: int | None = None

    for sent in sentences:
        sent_stripped = sent.strip()
        if not sent_stripped:
            continue
        pos = text.find(sent_stripped, cursor)
        if pos == -1:
            pos = cursor
        cursor = pos + len(sent_stripped)

        if len(sent_stripped) > max_body_chars:
            # Flush pending sentences first
            if current_parts and current_start is not None:
                joined = " ".join(current_parts)
                units.append((base_offset + current_start, base_offset + pos, joined))
                current_parts = []
                current_start = None
            # Hard-slice very long sentence cleanly on whitespace
            local_pos = 0
            while local_pos < len(sent_stripped):
                end_pos = min(local_pos + max_body_chars, len(sent_stripped))
                if end_pos < len(sent_stripped):
                    ws = sent_stripped.rfind(" ", local_pos + max_body_chars // 2, end_pos)
                    if ws != -1:
                        end_pos = ws
                slice_txt = sent_stripped[local_pos:end_pos].strip()
                if slice_txt:
                    units.append(
                        (
                            base_offset + pos + local_pos,
                            base_offset + pos + end_pos,
                            slice_txt,
                        )
                    )
                local_pos = max(end_pos, local_pos + 1)
            continue

        candidate_len = (
            sum(len(p) for p in current_parts) + len(current_parts) + len(sent_stripped)
        )
        if current_parts and candidate_len > max_body_chars and current_start is not None:
            joined = " ".join(current_parts)
            units.append((base_offset + current_start, base_offset + pos, joined))
            current_parts = [sent_stripped]
            current_start = pos
        else:
            if current_start is None:
                current_start = pos
            current_parts.append(sent_stripped)

    if current_parts and current_start is not None:
        joined = " ".join(current_parts)
        units.append((base_offset + current_start, base_offset + len(text), joined))

    return units


def chunk_legal_document(
    *,
    jurisdiction: str,
    citation: str,
    title: str,
    content_text: str,
    max_chars: int = 1600,
    overlap_chars: int = 200,
    max_chunks: int = 40,
) -> list[TextChunk]:
    """Split a legal document into overlapping context-prefixed chunks aligned to legal paragraphs."""
    body = content_text.replace("\x00", "").strip()
    if not body:
        return []

    header = _build_header(jurisdiction, citation, title)
    effective_max = max(300, max_chars)
    body_budget = max(200, effective_max - len(header))
    effective_overlap = min(max(0, overlap_chars), body_budget // 3)

    # Locate paragraphs and their spans in body
    atomic_units: list[tuple[int, int, str]] = []
    pos = 0
    for match in _PARAGRAPH_SPLIT_RE.finditer(body):
        seg = body[pos : match.start()].strip()
        if seg:
            seg_start = body.find(seg, pos)
            atomic_units.extend(_split_oversized_unit(seg, seg_start, body_budget))
        pos = match.end()
    tail = body[pos:].strip()
    if tail:
        tail_start = body.find(tail, pos)
        atomic_units.extend(_split_oversized_unit(tail, tail_start, body_budget))

    if not atomic_units:
        return [
            TextChunk(
                chunk_index=0,
                chunk_text=f"{header}{body[:body_budget]}",
                char_start=0,
                char_end=min(len(body), body_budget),
            )
        ]

    chunks: list[TextChunk] = []
    cur_units: list[tuple[int, int, str]] = []
    cur_len = 0

    def _emit_current() -> None:
        if not cur_units:
            return
        body_text = "\n\n".join(u[2] for u in cur_units)
        chunks.append(
            TextChunk(
                chunk_index=len(chunks),
                chunk_text=f"{header}{body_text}",
                char_start=cur_units[0][0],
                char_end=cur_units[-1][1],
            )
        )

    for unit in atomic_units:
        if len(chunks) >= max_chunks:
            break
        unit_len = len(unit[2])
        sep_len = 2 if cur_units else 0
        if cur_units and (cur_len + sep_len + unit_len) > body_budget:
            _emit_current()
            if len(chunks) >= max_chunks:
                break
            # Build overlap tail from previous chunk if configured
            if effective_overlap > 0:
                overlap_units: list[tuple[int, int, str]] = []
                acc = 0
                for prev in reversed(cur_units):
                    if acc + len(prev[2]) <= effective_overlap or not overlap_units:
                        overlap_units.insert(0, prev)
                        acc += len(prev[2]) + 2
                        if acc >= effective_overlap:
                            break
                    else:
                        break
                # Only keep overlap if it leaves room for the new unit
                if acc + unit_len <= body_budget:
                    cur_units = overlap_units
                    cur_len = sum(len(u[2]) for u in cur_units) + max(0, 2 * (len(cur_units) - 1))
                else:
                    cur_units = []
                    cur_len = 0
            else:
                cur_units = []
                cur_len = 0

        cur_units.append(unit)
        cur_len += (2 if len(cur_units) > 1 else 0) + unit_len

    if cur_units and len(chunks) < max_chunks:
        _emit_current()

    return chunks
