/*
 * Copyright (c) 2025-2026 Detect Labs
 * SPDX-License-Identifier: MIT
 */

#ifndef MODEL_INFER_H
#define MODEL_INFER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/*
 * On-device model inference for Detect Edge DTM1 blobs (docs/model-blob-v1.md).
 *
 * Portable C99 with zero OS/RTOS dependencies (links only against -lm),
 * statically allocated (~11 KB RAM) with zero dynamic heap allocation.
 */

#ifdef __cplusplus
extern "C" {
#endif

#define MODEL_INFER_MAGIC0 'D'
#define MODEL_INFER_MAGIC1 'T'
#define MODEL_INFER_MAGIC2 'M'
#define MODEL_INFER_MAGIC3 '1'

#define MODEL_INFER_FORMAT_VERSION 1

/* Featurization versions this firmware computes. A blob's input_count must
 * equal its version's feature count. */
#define MODEL_INFER_FEATURIZATION_V1 1
#define MODEL_INFER_FEATURIZATION_V2 2
/* Highest featurization this firmware computes; reported in the model-info
 * characteristic so the app never sends a model the device cannot run. */
#define MODEL_INFER_MAX_FEATURIZATION_VERSION MODEL_INFER_FEATURIZATION_V2

/* Firmware static-allocation caps (match the exporter in model_blob.py). */
#define MODEL_INFER_MAX_INPUT 64
#define MODEL_INFER_MAX_HIDDEN 32
#define MODEL_INFER_MAX_LABELS 16
#define MODEL_INFER_MAX_WINDOW 1000
#define MODEL_INFER_MAX_LABEL_LEN 32

/* v1 featurization: 6 scalar + 3 axis-range + 3 axis-rms + 10*4 shape. */
#define MODEL_INFER_FEATURE_COUNT_V1 52
/* v2 featurization: v1, then gravity direction (3) + turn (1) + per-axis
 * velocity high/low (6). */
#define MODEL_INFER_FEATURE_COUNT_V2 62
/* Size of a feature buffer that fits any supported version. */
#define MODEL_INFER_MAX_FEATURES MODEL_INFER_FEATURE_COUNT_V2
#define MODEL_INFER_SHAPE_BINS 10
#define MODEL_INFER_SENSOR_RAIL_ABS 19.0f

#if MODEL_INFER_MAX_FEATURES > MODEL_INFER_MAX_INPUT
#error "feature count exceeds MODEL_INFER_MAX_INPUT"
#endif

typedef enum {
	MODEL_INFER_OK = 0,
	MODEL_INFER_ERR_SIZE = -1,
	MODEL_INFER_ERR_MAGIC = -2,
	MODEL_INFER_ERR_FORMAT_VERSION = -3,
	MODEL_INFER_ERR_FEATURIZATION_VERSION = -4,
	MODEL_INFER_ERR_CAPS = -5,
	MODEL_INFER_ERR_CRC = -6,
	MODEL_INFER_ERR_INPUT_COUNT = -7, /* input_count != version's feature count */
	MODEL_INFER_ERR_VALUES = -8,      /* NaN/Inf float or non-positive scale */
} model_infer_status_t;

typedef struct {
	uint16_t format_version;
	uint16_t featurization_version;
	uint32_t payload_crc32;
	uint16_t input_count;
	uint16_t hidden_count;
	uint16_t label_count;
	uint16_t sample_rate_hz;
	uint32_t window_points;

	char labels[MODEL_INFER_MAX_LABELS][MODEL_INFER_MAX_LABEL_LEN + 1];

	float means[MODEL_INFER_MAX_INPUT];
	float scales[MODEL_INFER_MAX_INPUT];
	float w1[MODEL_INFER_MAX_INPUT * MODEL_INFER_MAX_HIDDEN];  /* [input][hidden] */
	float b1[MODEL_INFER_MAX_HIDDEN];
	float w2[MODEL_INFER_MAX_HIDDEN * MODEL_INFER_MAX_LABELS]; /* [hidden][label] */
	float b2[MODEL_INFER_MAX_LABELS];
} model_infer_t;

/* Feature count of a featurization version, 0 if this firmware does not
 * implement it. */
uint16_t model_infer_feature_count(uint16_t featurization_version);

/*
 * Parse and validate a blob into `out`. Does not allocate. Accepts
 * featurization v1 and v2; input_count must equal that version's feature
 * count, so a parsed model's input_count always matches what
 * model_infer_features() writes for its featurization_version.
 */
model_infer_status_t model_infer_parse(const uint8_t *blob, size_t len,
				       model_infer_t *out);

/*
 * Extract the feature vector of `featurization_version` from a window of
 * `num_rows` [x,y,z] rows (row-major float array of length num_rows*3, m/s^2,
 * 100 Hz). `scratch` is caller-owned workspace of at least `num_rows` floats
 * used for per-axis median selection so this function stays reentrant without
 * blowing small RTOS thread stacks. Writes
 * model_infer_feature_count(featurization_version) floats (52 for v1, 62 for
 * v2) into `features`; a MODEL_INFER_MAX_FEATURES buffer fits any version.
 * Returns false on invalid arguments or an unknown version.
 */
bool model_infer_features(uint16_t featurization_version, const float *rows,
			  uint32_t num_rows, float duration_seconds,
			  float *scratch, float *features);

/*
 * Run inference on a feature vector of model->input_count floats. Writes
 * per-class probabilities into `probs` (label_count entries), returns the
 * argmax index; confidence is probs[return value].
 */
int model_infer_predict(const model_infer_t *model, const float *features,
			float *probs);

#ifdef __cplusplus
}
#endif

#endif /* MODEL_INFER_H */
