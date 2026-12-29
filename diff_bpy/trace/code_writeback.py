"""Write optimized parameters back into shader *source code*.

Replaces the literal RHS of each ``<socket>.default_value = <literal>`` whose
parameter carries a ``literal_ok`` :class:`SourceSpan`. Parameters set by
computed expressions (not literals), parameters that *share* one span (a single
assignment executed for several sockets, e.g. in a loop), and non-finite values
are skipped and reported, so the source is never edited incorrectly.
Pure Python -- no bpy.
"""

from __future__ import annotations

import ast
import math
import struct
import warnings
from typing import Tuple

from diff_bpy.params import ParamStore, SourceSpan


def _offset(src_bytes: bytes, line: int, col: int) -> int:
    """Byte offset of (1-based line, 0-based col) within ``src_bytes``.

    ast's ``col_offset`` / ``end_col_offset`` are UTF-8 *byte* offsets, so all
    span arithmetic must happen on the UTF-8-encoded source, not on the
    character string (non-ASCII text earlier on the line would shift the range).
    """
    lines = src_bytes.splitlines(keepends=True)
    return sum(len(l) for l in lines[: line - 1]) + col


def _format_float32(value) -> str:
    """Return the shortest decimal (up to 9 digits) preserving float32 bits."""
    target = struct.pack(">f", float(value))
    for precision in range(1, 10):
        text = format(float(value), f".{precision}g")
        try:
            reparsed = struct.pack(">f", float(text))
        except OverflowError:
            continue
        if reparsed == target:
            break
    else:
        raise ValueError(f"could not format value as an exact float32: {value!r}")
    if text[-1].isdigit() and "." not in text and "e" not in text.lower():
        text += ".0"
    return text


def _format(value, original_text: str) -> str:
    """Format the new value, preserving the original literal's extra components.

    For a color, the parameter holds RGB (3) but the source literal may be RGBA
    (4); we keep the trailing component(s) (e.g. alpha) from the original.
    """
    try:
        original = ast.literal_eval(original_text)
    except Exception:
        original = None

    if isinstance(value, list):
        vals = [_format_float32(x) for x in value]
        if isinstance(original, (list, tuple)) and len(original) > len(vals):
            vals.extend(repr(x) for x in original[len(vals):])
        return "(" + ", ".join(vals) + ")"
    return _format_float32(value)


def write_back_to_code(store: ParamStore, src: str) -> Tuple[str, list[str]]:
    """Return ``(new_src, skipped_param_ids)``.

    ``skipped_param_ids`` lists parameters that have a span but are not safe
    literal rewrites: computed (non-literal) RHS, parameters that share one
    span, and values that remain non-finite after write-back clamping. Shared
    spans and non-finite values are left untouched with a warning. A non-finite
    component leaves the entire vector/color literal untouched.
    """
    skipped: list[str] = []
    by_span: dict[SourceSpan, list[str]] = {}  # rewritable span -> param ids
    for pid, param in store.params.items():
        span = param.address.source
        if span is None:
            continue
        if not span.literal_ok:
            skipped.append(pid)
            continue
        by_span.setdefault(span, []).append(pid)

    raw = src.encode("utf-8")
    edits = []  # (byte start, byte end, new bytes)
    for span, pids in by_span.items():
        if len(pids) > 1:
            # One call-site executed for several sockets (e.g. a loop over
            # nodes): a single literal cannot represent multiple optimized
            # values, and duplicate same-offset edits would corrupt the source.
            warnings.warn(
                "write_back_to_code: parameters "
                + ", ".join(repr(p) for p in pids)
                + f" share one source span {span.start}-{span.end}"
                " (one assignment executed for several sockets); leaving the"
                " source untouched for them"
            )
            skipped.extend(pids)
            continue
        pid = pids[0]
        value = store[pid].to_blender()
        components = value if isinstance(value, list) else [value]
        if not all(math.isfinite(component) for component in components):
            warnings.warn(
                f"write_back_to_code: parameter {pid!r} has a non-finite value"
                f" {value!r} after clamping; leaving its source untouched",
                stacklevel=2,
            )
            skipped.append(pid)
            continue
        start = _offset(raw, span.start[0], span.start[1])
        end = _offset(raw, span.end[0], span.end[1])
        new_text = _format(value, raw[start:end].decode("utf-8"))
        edits.append((start, end, new_text.encode("utf-8")))

    # Apply from the end so earlier offsets stay valid.
    edits.sort(key=lambda e: e[0], reverse=True)
    out = raw
    for start, end, new_bytes in edits:
        out = out[:start] + new_bytes + out[end:]
    return out.decode("utf-8"), skipped
