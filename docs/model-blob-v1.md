# Model Blob Format v1

The binary contract between Detect Edge model training/export and on-device
inference runtimes. A "model" is pure data: firmware ships one fixed inference
routine and loads any blob that conforms to this specification (embedded as a C
array or stored in flash/LittleFS).

Golden rule: **the trainer/exporter and the C runtime in this repo must both
match this specification.** Any change to the feature pipeline or math bumps
`featurization_version`; any change to the byte layout bumps `format_version`.
The runtime refuses blobs whose versions it does not implement.

## 1. Byte layout

All integers little-endian. All floats IEEE-754 binary32 little-endian.

### Header (28 bytes)

| Offset | Size | Field                  | Value / meaning |
|-------:|-----:|------------------------|-----------------|
| 0      | 4    | magic                  | ASCII `DTM1` (`44 54 4D 31`) |
| 4      | 2    | `format_version`       | `1` |
| 6      | 2    | `featurization_version`| `1` or `2` (§2, §2a) |
| 8      | 4    | `payload_crc32`        | CRC-32 (IEEE 802.3, zlib `crc32`) of all bytes from offset 12 to end of blob |
| 12     | 2    | `input_count`          | feature dimension; must equal the featurization version's count (52 for v1, 62 for v2) |
| 14     | 2    | `hidden_count`         | hidden units (6..32, see §3) |
| 16     | 2    | `label_count`          | number of classes (>= 2) |
| 18     | 2    | `sample_rate_hz`       | expected accel sample rate (100) |
| 20     | 4    | `window_points`        | samples per inference window, chosen per model by the API (200, 300 or 500 → 2, 3 or 5 s @ 100 Hz) |
| 24     | 4    | reserved               | `0` |

### Labels

Immediately after the header: `label_count` entries, each
`u8 length` (`1..255`) followed by that many UTF-8 bytes (no terminator). Order is
**sorted ascending by Python `sorted()` on the label strings** — it defines
the class index used everywhere (training, blob arrays, the on-device
inference-result notification). Firmware stores up to 32 bytes per label for
debug logging and always reports the numeric `label_index` over BLE.

### Float arrays

Contiguous float32 arrays, in this order:

| Array   | Length                        | Layout |
|---------|-------------------------------|--------|
| `means` | `input_count`                 | per-feature standardization mean |
| `scales`| `input_count`                 | per-feature standardization scale (never 0; trainer substitutes 1.0 when std <= 1e-9) |
| `w1`    | `input_count * hidden_count`  | input-major: `w1[i][h]` at index `i * hidden_count + h` |
| `b1`    | `hidden_count`                | |
| `w2`    | `hidden_count * label_count`  | hidden-major: `w2[h][c]` at index `h * label_count + c` |
| `b2`    | `label_count`                 | |

Total size example (52 features, 16 hidden, 4 labels, short label strings):
28 + ~40 + 4·(52+52+832+16+64+4) ≈ **4.2 KB**.

Firmware caps for static allocation: `input_count <= 64`,
`hidden_count <= 32`, `label_count <= 16`, `window_points <= 1000`. Reject
blobs exceeding any cap.

## 2. Featurization v1 (52 features)

Input: a window of `window_points` rows of `[x, y, z]` accelerometer values in
m/s², plus the window duration in seconds (`window_points / sample_rate_hz`).

Definitions (`N` = row count, axes indexed 0..2):

1. `center[a] = median(axis a)` — median: sort, middle element for odd `N`,
   mean of the two middle elements for even `N`.
2. `centered[r][a] = rows[r][a] - center[a]`
3. `mag[r] = sqrt(Σ_a centered[r][a]²)`
4. `centered_rms = sqrt(mean(mag[r]²))`
5. `max_centered_peak = max(mag)`, `peak_index = argmax(mag)` (first max)
6. `peak_edge_fraction = min(peak_index, N-1-peak_index) / max(N-1, 1)`
7. `axis_range[a] = max(raw axis a) - min(raw axis a)`  (**raw**, not centered)
8. `axis_rms[a] = sqrt(mean(centered[·][a]²))`
9. `peak_to_peak = max_a(axis_range[a])`
10. `clipped_ratio = count(|raw value| >= 19.0) / max(N*3, 1)`
    (rail constant `SENSOR_RAIL_ABS = 19.0`)
11. Shape features, 10 bins: for `bin k` in 0..9, rows
    `start = floor(N*k/10)` to `end = max(floor(N*(k+1)/10), start+1)`
    (exclusive), `shape_scale = max(max_centered_peak, 0.001)`:
    - 3 features: `mean(centered[·][a]) / shape_scale` for each axis
    - 1 feature: `mean(mag[·]) / shape_scale`
    Empty bin → four `0.0`s. (With `N = window_points = 500` no bin is empty.)

Feature vector, in exact order (log1p = `ln(1 + v)`):

```
[ log1p(centered_rms),
  log1p(peak_to_peak),
  log1p(max_centered_peak),
  log1p(max(duration_seconds, 0)),
  clipped_ratio * 5,
  peak_edge_fraction,
  log1p(axis_range[0..2]),        # 3
  log1p(axis_rms[0..2]),          # 3
  shape bin 0 (ax0, ax1, ax2, mag),
  ...
  shape bin 9 (ax0, ax1, ax2, mag) ]   # 40
```

6 + 3 + 3 + 40 = **52**.

## 2a. Featurization v2 (62 features)

The 52 v1 numbers (§2, unchanged), then 10 more computed from the same raw
window rows `r[0..N-1]` (`[x, y, z]` in m/s², gravity included; the window is
sampled at 100 Hz, so one row is 0.01 s). The runtime uses double-precision
accumulators for the sums and the running velocity.

1. **Gravity direction** (3): `mean[a] = (1/N) · Σ_i r[i][a]`, scaled to
   length 1. If the length is `< 1e-6`, all three are `0`.
2. **Turn** (1): `k = max(1, N / 5)` (integer division).
   `start` = mean of the first `k` rows, `end` = mean of the last `k` rows,
   each scaled to length 1;
   `turn = acos(clamp(dot(start, end), -1, 1))` in radians. If either length
   is `< 1e-6`, `turn = 0`.
3. **Velocity swing** (6): for each axis `a` in x, y, z: `v = 0`,
   `high = 0`, `low = 0`; for each row in order:
   `v += (r[i][a] - mean[a]) * 0.01`, `high = max(high, v)`,
   `low = min(low, v)`.

Feature vector, in exact order:

```
[ v1 features (52),
  gravity x, gravity y, gravity z,
  turn,
  x high, x low, y high, y low, z high, z low ]
```

52 + 3 + 1 + 6 = **62**. Same parity tolerance as v1 (2e-3 per feature).

## 3. Inference

Single-hidden-layer MLP (`tanh` hidden activation, `softmax` output):

```
x[i]      = (feature[i] - means[i]) / scales[i]
hidden[h] = tanh(b1[h] + Σ_i x[i] * w1[i][h])
logit[c]  = b2[c] + Σ_h hidden[h] * w2[h][c]
prob      = softmax(logit)        # exp(clamp(logit - max_logit, -60, 60)) / Σ
predicted = argmax(prob); confidence = prob[predicted]
```

`hidden_count` is chosen by the trainer as
`min(32, max(6, floor(sqrt(input_count * label_count)) + 4))` — the firmware
does not care; it reads the header.

The API computes in float64; the device in float32. Parity tolerance for
tests: per-class probability within **1e-3** and identical argmax on the
golden vectors (see §5). Larger drift means an implementation bug, not a
tolerance problem.

## 4. Firmware behavior

- Load `/lfs/model.bin` at boot and after an SMP reset following an upload.
- Validate: magic, `format_version == 1`, `featurization_version` ∈ {1, 2},
  `input_count` equal to that version's feature count (52 for v1, 62 for
  v2), size consistency against header counts and caps, `payload_crc32`.
  (Firmware before featurization v2 accepts only `featurization_version == 1`.)
- Inference computes the feature vector of the loaded model's
  `featurization_version` (§2 or §2a).
- Any failure → discard, run in **no-model** mode; report state via the
  model-info characteristic. Never crash on blob contents.
- Model-info (read, characteristic `137317c6-7e00-40d1-b5d8-dbf1523287f4`),
  11 bytes, little-endian, packed:

  | Offset | Size | Field                   | Meaning |
  |-------:|-----:|-------------------------|---------|
  | 0      | 1    | `state`                 | 0 = no model, 1 = active |
  | 1      | 2    | `format_version`        | of the loaded model, 0 if none |
  | 3      | 2    | `featurization_version` | of the loaded model, 0 if none |
  | 5      | 4    | `payload_crc32`         | of the loaded model, 0 if none |
  | 9      | 1    | `label_count`           | of the loaded model, 0 if none |
  | 10     | 1    | `max_featurization`     | highest featurization version this firmware computes (`2`), reported whether or not a model is loaded |

  Firmware before featurization v2 sends only the first 10 bytes; treat a
  10-byte read as `max_featurization = 1`. The app reads this before
  uploading and does not send a model whose featurization exceeds it.
  The app verifies a deploy by comparing `payload_crc32` with the export
  metadata.
- Inference-result (notify): `u8 label_index`, `u8 confidence_pct`,
  `u16 sequence`, emitted per completed window while a model is active.

## 5. Golden vectors

`tests/firmware_goldens.h` pins deterministic v1 (52-feature) and v2
(62-feature) blobs, raw 500-sample accelerometer windows, expected feature
vectors, and expected class probabilities. Run `tests/test_infer.c` to verify
that any port or optimization matches the float64 reference within §3's
tolerances.
