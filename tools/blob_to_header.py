#!/usr/bin/env python3
"""Convert a Detect Edge DTM1 binary model blob (.bin) into a C header array.

Validates the DTM1 header, featurization version, CRC-32 checksum, labels, and
float payload length before writing a clean header ready to include in
`examples/thingy53/src/model_data.h` or any C99 firmware project.

Usage:
    python3 tools/blob_to_header.py model.bin -o examples/thingy53/src/model_data.h
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import re
import struct
import sys
import zlib

HEADER_SIZE = 28
MAGIC = b"DTM1"
SUPPORTED_FORMAT_VERSION = 1
FEATURE_COUNTS = {1: 52, 2: 62}
MAX_HIDDEN = 32
MAX_LABELS = 16
MAX_WINDOW = 1000
SYMBOL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class ModelSummary:
    format_version: int
    featurization_version: int
    payload_crc32: int
    input_count: int
    hidden_count: int
    label_count: int
    sample_rate_hz: int
    window_points: int
    labels: tuple[str, ...]
    byte_length: int


def parse_dtm1_blob(data: bytes) -> ModelSummary:
    """Validate a DTM1 binary blob and return its parsed metadata summary."""
    if len(data) < HEADER_SIZE:
        raise ValueError(f"Blob too short ({len(data)} bytes < {HEADER_SIZE}-byte header)")

    if data[:4] != MAGIC:
        raise ValueError(f"Invalid magic {data[:4]!r}; expected {MAGIC!r}")

    (
        format_version,
        featurization_version,
        payload_crc32,
        input_count,
        hidden_count,
        label_count,
        sample_rate_hz,
        window_points,
        reserved,
    ) = struct.unpack_from("<HHIHHHHII", data, 4)

    if format_version != SUPPORTED_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported format_version={format_version}; expected {SUPPORTED_FORMAT_VERSION}"
        )

    expected_inputs = FEATURE_COUNTS.get(featurization_version)
    if expected_inputs is None:
        raise ValueError(
            f"Unsupported featurization_version={featurization_version}; expected one of {sorted(FEATURE_COUNTS)}"
        )

    if input_count != expected_inputs:
        raise ValueError(
            f"input_count={input_count} does not match featurization v{featurization_version} ({expected_inputs})"
        )

    if not (1 <= hidden_count <= MAX_HIDDEN):
        raise ValueError(f"hidden_count={hidden_count} out of range 1..{MAX_HIDDEN}")
    if not (2 <= label_count <= MAX_LABELS):
        raise ValueError(f"label_count={label_count} out of range 2..{MAX_LABELS}")
    if not (1 <= window_points <= MAX_WINDOW):
        raise ValueError(f"window_points={window_points} out of range 1..{MAX_WINDOW}")
    if reserved != 0:
        raise ValueError(f"Non-zero reserved header field ({reserved})")

    computed_crc = zlib.crc32(data[12:]) & 0xFFFFFFFF
    if computed_crc != payload_crc32:
        raise ValueError(
            f"CRC-32 mismatch: header=0x{payload_crc32:08x}, computed=0x{computed_crc:08x}"
        )

    off = HEADER_SIZE
    labels: list[str] = []
    for i in range(label_count):
        if off >= len(data):
            raise ValueError(f"Truncated label table at index {i}")
        label_len = data[off]
        off += 1
        if label_len == 0 or off + label_len > len(data):
            raise ValueError(f"Invalid label length {label_len} at index {i}")
        labels.append(data[off : off + label_len].decode("utf-8", errors="replace"))
        off += label_len

    float_count = (
        input_count * 2
        + input_count * hidden_count
        + hidden_count
        + hidden_count * label_count
        + label_count
    )
    expected_len = off + 4 * float_count
    if len(data) != expected_len:
        raise ValueError(
            f"Blob byte length mismatch: got {len(data)}, expected {expected_len}"
        )

    floats = struct.unpack_from(f"<{float_count}f", data, off)
    if any(not math.isfinite(v) for v in floats):
        raise ValueError("Blob contains NaN or Inf float weights")
    scales = floats[input_count : input_count * 2]
    if any(v <= 0.0 for v in scales):
        raise ValueError("Blob contains non-positive standardization scale")

    return ModelSummary(
        format_version=format_version,
        featurization_version=featurization_version,
        payload_crc32=payload_crc32,
        input_count=input_count,
        hidden_count=hidden_count,
        label_count=label_count,
        sample_rate_hz=sample_rate_hz,
        window_points=window_points,
        labels=tuple(labels),
        byte_length=len(data),
    )


def format_c_header(
    data: bytes,
    summary: ModelSummary,
    *,
    symbol: str = "detect_model_blob",
    source_name: str = "model.bin",
    guard: str | None = None,
) -> str:
    """Format validated DTM1 bytes into a clean C99 header file."""
    if not SYMBOL_RE.match(symbol):
        raise ValueError(f"Invalid C identifier for --symbol: {symbol!r}")

    guard_name = guard or f"{symbol.upper()}_H"
    if not SYMBOL_RE.match(guard_name):
        raise ValueError(f"Invalid header guard identifier: {guard_name!r}")

    labels_csv = ", ".join(f'"{label}"' for label in summary.labels)
    window_s = (
        summary.window_points / summary.sample_rate_hz
        if summary.sample_rate_hz > 0
        else 0.0
    )

    lines = [
        f"/* Auto-generated by tools/blob_to_header.py from {source_name}.",
        f" * Format: DTM1 v{summary.format_version} · Featurization: v{summary.featurization_version} ({summary.input_count} features)",
        f" * CRC-32: 0x{summary.payload_crc32:08x} · Size: {summary.byte_length} bytes",
        f" * Window: {summary.window_points} samples @ {summary.sample_rate_hz} Hz ({window_s:.2f} s)",
        f" * Labels ({summary.label_count}): {labels_csv}",
        " */",
        "",
        f"#ifndef {guard_name}",
        f"#define {guard_name}",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        f"static const uint8_t {symbol}[{summary.byte_length}] = {{",
    ]

    for offset in range(0, len(data), 12):
        chunk = data[offset : offset + 12]
        hex_items = ", ".join(f"0x{b:02x}" for b in chunk)
        lines.append(f"\t{hex_items},")

    lines.extend(
        [
            "};",
            "",
            f"static const size_t {symbol}_len = sizeof({symbol});",
            "",
            f"#endif /* {guard_name} */",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a Detect Edge DTM1 .bin model blob and generate a C header."
    )
    parser.add_argument("input", type=Path, help="Path to input .bin DTM1 model file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Path to output .h file (prints to stdout if omitted)",
    )
    parser.add_argument(
        "--symbol",
        default="detect_model_blob",
        help="C array symbol name (default: detect_model_blob)",
    )
    parser.add_argument(
        "--guard",
        default=None,
        help="Include guard macro name (default: <SYMBOL>_H)",
    )
    args = parser.parse_args(argv)

    data = args.input.read_bytes()
    summary = parse_dtm1_blob(data)
    header = format_c_header(
        data,
        summary,
        symbol=args.symbol,
        source_name=args.input.name,
        guard=args.guard,
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(header, encoding="utf-8")
        print(
            f"Wrote {args.output} ({summary.byte_length} bytes, crc=0x{summary.payload_crc32:08x}, "
            f"featurization=v{summary.featurization_version}, labels={list(summary.labels)})",
            file=sys.stderr,
        )
    else:
        sys.stdout.write(header)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
