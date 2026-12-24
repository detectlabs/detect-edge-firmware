"""Unit tests for tools/blob_to_header.py."""

from __future__ import annotations

from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from blob_to_header import format_c_header, main, parse_dtm1_blob


def _make_dtm1_blob(
    *,
    featurization_version: int = 2,
    labels: tuple[str, ...] = ("knock", "other"),
    hidden_count: int = 8,
    sample_rate_hz: int = 100,
    window_points: int = 300,
) -> bytes:
    input_count = 62 if featurization_version == 2 else 52
    label_count = len(labels)

    label_bytes = bytearray()
    for label in labels:
        enc = label.encode("utf-8")
        label_bytes.append(len(enc))
        label_bytes.extend(enc)

    means = [0.0] * input_count
    scales = [1.0] * input_count
    w1 = [0.01] * (input_count * hidden_count)
    b1 = [0.0] * hidden_count
    w2 = [0.01] * (hidden_count * label_count)
    b2 = [0.0] * label_count
    floats = means + scales + w1 + b1 + w2 + b2

    payload = (
        struct.pack(
            "<HHHHII",
            input_count,
            hidden_count,
            label_count,
            sample_rate_hz,
            window_points,
            0,
        )
        + bytes(label_bytes)
        + struct.pack(f"<{len(floats)}f", *floats)
    )
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header_prefix = struct.pack("<4sHHI", b"DTM1", 1, featurization_version, crc)
    return header_prefix + payload


class BlobToHeaderTests(unittest.TestCase):
    def test_parses_and_formats_valid_v2_blob(self):
        blob = _make_dtm1_blob(featurization_version=2, labels=("knock", "other"))
        summary = parse_dtm1_blob(blob)
        self.assertEqual(summary.featurization_version, 2)
        self.assertEqual(summary.input_count, 62)
        self.assertEqual(summary.labels, ("knock", "other"))
        self.assertEqual(summary.window_points, 300)

        header = format_c_header(blob, summary, source_name="knock.bin")
        self.assertIn("static const uint8_t detect_model_blob[", header)
        self.assertIn("static const size_t detect_model_blob_len = sizeof(detect_model_blob);", header)
        self.assertIn("0x44, 0x54, 0x4d, 0x31", header)

    def test_rejects_corrupted_crc(self):
        blob = bytearray(_make_dtm1_blob())
        blob[-1] ^= 0xFF
        with self.assertRaisesRegex(ValueError, "CRC-32 mismatch"):
            parse_dtm1_blob(bytes(blob))

    def test_cli_writes_header_file(self):
        blob = _make_dtm1_blob(featurization_version=1, labels=("open", "still"))
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "door.bin"
            out_path = Path(tmp) / "model_data.h"
            in_path.write_bytes(blob)
            rc = main([str(in_path), "-o", str(out_path), "--symbol", "door_model"])
            self.assertEqual(rc, 0)
            text = out_path.read_text(encoding="utf-8")
            self.assertIn("static const uint8_t door_model[", text)
            self.assertIn("#ifndef DOOR_MODEL_H", text)


if __name__ == "__main__":
    unittest.main()
