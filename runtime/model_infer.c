/*
 * Copyright (c) 2025-2026 Detect Labs
 * SPDX-License-Identifier: MIT
 */

#include "model_infer.h"

#include <math.h>
#include <string.h>

/* --- CRC-32 (IEEE 802.3, matches Python zlib.crc32) ---------------------- */

static uint32_t crc32_ieee(const uint8_t *data, size_t len)
{
	uint32_t crc = 0xFFFFFFFFu;
	for (size_t i = 0; i < len; i++) {
		crc ^= data[i];
		for (int bit = 0; bit < 8; bit++) {
			uint32_t mask = -(int32_t)(crc & 1u);
			crc = (crc >> 1) ^ (0xEDB88320u & mask);
		}
	}
	return ~crc;
}

/* --- little-endian readers ----------------------------------------------- */

static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }

static uint32_t rd_u32(const uint8_t *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
	       ((uint32_t)p[3] << 24);
}

static float rd_f32(const uint8_t *p)
{
	uint32_t bits = rd_u32(p);
	float f;
	memcpy(&f, &bits, sizeof(f));
	return f;
}

#define HEADER_SIZE 28

uint16_t model_infer_feature_count(uint16_t featurization_version)
{
	switch (featurization_version) {
	case MODEL_INFER_FEATURIZATION_V1:
		return MODEL_INFER_FEATURE_COUNT_V1;
	case MODEL_INFER_FEATURIZATION_V2:
		return MODEL_INFER_FEATURE_COUNT_V2;
	default:
		return 0;
	}
}

model_infer_status_t model_infer_parse(const uint8_t *blob, size_t len,
				       model_infer_t *out)
{
	if (len < HEADER_SIZE) {
		return MODEL_INFER_ERR_SIZE;
	}
	if (blob[0] != MODEL_INFER_MAGIC0 || blob[1] != MODEL_INFER_MAGIC1 ||
	    blob[2] != MODEL_INFER_MAGIC2 || blob[3] != MODEL_INFER_MAGIC3) {
		return MODEL_INFER_ERR_MAGIC;
	}

	uint16_t format_version = rd_u16(blob + 4);
	if (format_version != MODEL_INFER_FORMAT_VERSION) {
		return MODEL_INFER_ERR_FORMAT_VERSION;
	}
	uint16_t featurization_version = rd_u16(blob + 6);
	uint16_t feature_count = model_infer_feature_count(featurization_version);
	if (feature_count == 0) {
		return MODEL_INFER_ERR_FEATURIZATION_VERSION;
	}

	uint32_t crc = rd_u32(blob + 8);
	uint16_t input_count = rd_u16(blob + 12);
	uint16_t hidden_count = rd_u16(blob + 14);
	uint16_t label_count = rd_u16(blob + 16);
	uint16_t sample_rate_hz = rd_u16(blob + 18);
	uint32_t window_points = rd_u32(blob + 20);
	uint32_t reserved = rd_u32(blob + 24);

	if (input_count == 0 || input_count > MODEL_INFER_MAX_INPUT ||
	    hidden_count == 0 || hidden_count > MODEL_INFER_MAX_HIDDEN ||
	    label_count < 2 || label_count > MODEL_INFER_MAX_LABELS ||
	    window_points == 0 || window_points > MODEL_INFER_MAX_WINDOW ||
	    reserved != 0) {
		return MODEL_INFER_ERR_CAPS;
	}
	/* The feature vector is exactly the version's count; predict reads
	 * input_count of them. */
	if (input_count != feature_count) {
		return MODEL_INFER_ERR_INPUT_COUNT;
	}

	if (crc != crc32_ieee(blob + 12, len - 12)) {
		return MODEL_INFER_ERR_CRC;
	}

	/* Walk labels. Wire format allows 1..255 UTF-8 bytes; firmware only uses
	 * label strings for debug logs (BLE notifications carry label_index), so
	 * longer labels are truncated cleanly into the 32-byte debug buffer. */
	size_t off = HEADER_SIZE;
	for (uint16_t i = 0; i < label_count; i++) {
		if (off >= len) {
			return MODEL_INFER_ERR_SIZE;
		}
		uint8_t label_len = blob[off++];
		if (label_len == 0 || off + label_len > len) {
			return MODEL_INFER_ERR_SIZE;
		}
		size_t copy_len = label_len <= MODEL_INFER_MAX_LABEL_LEN
					  ? label_len
					  : MODEL_INFER_MAX_LABEL_LEN;
		memcpy(out->labels[i], blob + off, copy_len);
		out->labels[i][copy_len] = '\0';
		off += label_len;
	}

	size_t float_count = (size_t)input_count * 2 +
			     (size_t)input_count * hidden_count + hidden_count +
			     (size_t)hidden_count * label_count + label_count;
	if (off + 4 * float_count != len) {
		return MODEL_INFER_ERR_SIZE;
	}

	out->format_version = format_version;
	out->featurization_version = featurization_version;
	out->payload_crc32 = crc;
	out->input_count = input_count;
	out->hidden_count = hidden_count;
	out->label_count = label_count;
	out->sample_rate_hz = sample_rate_hz;
	out->window_points = window_points;

	const uint8_t *p = blob + off;
	for (uint16_t i = 0; i < input_count; i++) {
		float v = rd_f32(p); p += 4;
		if (!isfinite(v)) return MODEL_INFER_ERR_VALUES;
		out->means[i] = v;
	}
	for (uint16_t i = 0; i < input_count; i++) {
		float v = rd_f32(p); p += 4;
		if (!isfinite(v) || v <= 0.0f) return MODEL_INFER_ERR_VALUES;
		out->scales[i] = v;
	}
	for (uint16_t i = 0; i < (uint16_t)(input_count * hidden_count); i++) {
		float v = rd_f32(p); p += 4;
		if (!isfinite(v)) return MODEL_INFER_ERR_VALUES;
		out->w1[i] = v;
	}
	for (uint16_t i = 0; i < hidden_count; i++) {
		float v = rd_f32(p); p += 4;
		if (!isfinite(v)) return MODEL_INFER_ERR_VALUES;
		out->b1[i] = v;
	}
	for (uint16_t i = 0; i < (uint16_t)(hidden_count * label_count); i++) {
		float v = rd_f32(p); p += 4;
		if (!isfinite(v)) return MODEL_INFER_ERR_VALUES;
		out->w2[i] = v;
	}
	for (uint16_t i = 0; i < label_count; i++) {
		float v = rd_f32(p); p += 4;
		if (!isfinite(v)) return MODEL_INFER_ERR_VALUES;
		out->b2[i] = v;
	}

	return MODEL_INFER_OK;
}

/* --- feature extraction (mirror of _analyze_sample_signal, v1) ----------- */

static inline void swap_f(float *a, float *b)
{
	float tmp = *a;
	*a = *b;
	*b = tmp;
}

/* Iterative 3-way Quickselect (Dutch National Flag partition) with
 * median-of-three pivot. Average O(n), O(1) stack, handles constant or
 * heavily duplicated windows in a single pass. */
static void quickselect_kth(float *a, uint32_t n, uint32_t k)
{
	uint32_t lo = 0;
	uint32_t hi = n - 1;

	while (lo < hi) {
		uint32_t mid = lo + (hi - lo) / 2;
		if (a[mid] < a[lo]) swap_f(&a[mid], &a[lo]);
		if (a[hi] < a[lo]) swap_f(&a[hi], &a[lo]);
		if (a[hi] < a[mid]) swap_f(&a[hi], &a[mid]);
		float pivot = a[mid];

		uint32_t lt = lo;
		uint32_t i = lo;
		uint32_t gt = hi;

		while (i <= gt) {
			if (a[i] < pivot) {
				swap_f(&a[lt], &a[i]);
				lt++;
				i++;
			} else if (a[i] > pivot) {
				swap_f(&a[i], &a[gt]);
				if (gt == 0) {
					break;
				}
				gt--;
			} else {
				i++;
			}
		}

		if (k < lt) {
			hi = lt - 1;
		} else if (k > gt) {
			lo = gt + 1;
		} else {
			return;
		}
	}
}

static float median_quickselect(float *scratch, uint32_t n)
{
	uint32_t mid = n / 2;
	quickselect_kth(scratch, n, mid);
	float upper = scratch[mid];
	if (n & 1u) {
		return upper;
	}
	/* All elements in scratch[0 .. mid - 1] are <= upper; their maximum
	 * is the (mid - 1)-th order statistic. */
	float lower = scratch[0];
	for (uint32_t i = 1; i < mid; i++) {
		if (scratch[i] > lower) {
			lower = scratch[i];
		}
	}
	return (lower + upper) * 0.5f;
}

/* The 52 v1 features into features[0..51]; num_rows > 0, scratch has >= num_rows floats. */
static void features_v1(const float *rows, uint32_t num_rows,
			float duration_seconds, float *scratch, float *features)
{
	/* Per-axis median center. */
	float centers[3];
	for (int a = 0; a < 3; a++) {
		for (uint32_t r = 0; r < num_rows; r++) {
			scratch[r] = rows[r * 3 + a];
		}
		centers[a] = median_quickselect(scratch, num_rows);
	}

	double sum_mag_sq = 0.0;
	float max_centered_peak = 0.0f;
	uint32_t peak_index = 0;
	double axis_sq_sum[3] = {0.0, 0.0, 0.0};
	float axis_min[3], axis_max[3];
	uint32_t clipped = 0;

	for (int a = 0; a < 3; a++) {
		axis_min[a] = rows[a];
		axis_max[a] = rows[a];
	}

	for (uint32_t r = 0; r < num_rows; r++) {
		float c0 = rows[r * 3 + 0] - centers[0];
		float c1 = rows[r * 3 + 1] - centers[1];
		float c2 = rows[r * 3 + 2] - centers[2];
		float mag = sqrtf(c0 * c0 + c1 * c1 + c2 * c2);
		sum_mag_sq += (double)mag * mag;
		if (mag > max_centered_peak) {
			max_centered_peak = mag;
			peak_index = r;
		}
		axis_sq_sum[0] += (double)c0 * c0;
		axis_sq_sum[1] += (double)c1 * c1;
		axis_sq_sum[2] += (double)c2 * c2;
		for (int a = 0; a < 3; a++) {
			float raw = rows[r * 3 + a];
			if (raw < axis_min[a]) axis_min[a] = raw;
			if (raw > axis_max[a]) axis_max[a] = raw;
			if (fabsf(raw) >= MODEL_INFER_SENSOR_RAIL_ABS) clipped++;
		}
	}

	float centered_rms = (float)sqrt(sum_mag_sq / (double)num_rows);
	float axis_range[3], axis_rms[3];
	float peak_to_peak = 0.0f;
	for (int a = 0; a < 3; a++) {
		axis_range[a] = axis_max[a] - axis_min[a];
		if (axis_range[a] > peak_to_peak) peak_to_peak = axis_range[a];
		axis_rms[a] = (float)sqrt(axis_sq_sum[a] / (double)num_rows);
	}
	uint32_t denom = num_rows * 3u;
	if (denom == 0) denom = 1;
	float clipped_ratio = (float)clipped / (float)denom;
	float peak_edge_fraction =
		(float)(peak_index < (num_rows - 1 - peak_index)
				? peak_index
				: (num_rows - 1 - peak_index)) /
		(float)(num_rows > 1 ? (num_rows - 1) : 1);

	int idx = 0;
	features[idx++] = log1pf(centered_rms);
	features[idx++] = log1pf(peak_to_peak);
	features[idx++] = log1pf(max_centered_peak);
	features[idx++] = log1pf(duration_seconds > 0.0f ? duration_seconds : 0.0f);
	features[idx++] = clipped_ratio * 5.0f;
	features[idx++] = peak_edge_fraction;
	for (int a = 0; a < 3; a++) features[idx++] = log1pf(axis_range[a]);
	for (int a = 0; a < 3; a++) features[idx++] = log1pf(axis_rms[a]);

	float shape_scale = max_centered_peak > 0.001f ? max_centered_peak : 0.001f;
	for (int b = 0; b < MODEL_INFER_SHAPE_BINS; b++) {
		uint32_t start = (uint32_t)((uint64_t)num_rows * b / MODEL_INFER_SHAPE_BINS);
		uint32_t end = (uint32_t)((uint64_t)num_rows * (b + 1) / MODEL_INFER_SHAPE_BINS);
		if (end < start + 1) end = start + 1;
		if (end > num_rows) end = num_rows;

		double sum_a[3] = {0.0, 0.0, 0.0};
		double sum_mag = 0.0;
		uint32_t count = 0;
		for (uint32_t r = start; r < end; r++) {
			float c0 = rows[r * 3 + 0] - centers[0];
			float c1 = rows[r * 3 + 1] - centers[1];
			float c2 = rows[r * 3 + 2] - centers[2];
			sum_a[0] += c0;
			sum_a[1] += c1;
			sum_a[2] += c2;
			sum_mag += sqrt((double)c0 * c0 + (double)c1 * c1 + (double)c2 * c2);
			count++;
		}
		if (count == 0) {
			features[idx++] = 0.0f;
			features[idx++] = 0.0f;
			features[idx++] = 0.0f;
			features[idx++] = 0.0f;
		} else {
			for (int a = 0; a < 3; a++) {
				features[idx++] = (float)(sum_a[a] / count) / shape_scale;
			}
			features[idx++] = (float)(sum_mag / count) / shape_scale;
		}
	}
}

/* --- featurization v2 extras (docs/model-blob-v1.md §2a) ----------------- */

/* Rows are 100 Hz: one row is 0.01 s. */
#define V2_SECONDS_PER_ROW 0.01
/* Shorter than this the sensor reads no gravity: no direction to report. */
#define V2_MIN_GRAVITY 1e-6

/* Mean of rows[first .. first+count-1], per axis; count > 0. */
static void mean_rows(const float *rows, uint32_t first, uint32_t count,
		      double mean[3])
{
	double sum[3] = {0.0, 0.0, 0.0};
	for (uint32_t r = first; r < first + count; r++) {
		sum[0] += (double)rows[r * 3 + 0];
		sum[1] += (double)rows[r * 3 + 1];
		sum[2] += (double)rows[r * 3 + 2];
	}
	for (int a = 0; a < 3; a++) {
		mean[a] = sum[a] / (double)count;
	}
}

/* Scale v to length 1 into out; false (out untouched) if shorter than
 * V2_MIN_GRAVITY. */
static bool unit3(const double v[3], double out[3])
{
	double length = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
	if (length < V2_MIN_GRAVITY) {
		return false;
	}
	for (int a = 0; a < 3; a++) {
		out[a] = v[a] / length;
	}
	return true;
}

/* The 10 numbers v2 adds after v1's 52, into features[0..9]; num_rows > 0.
 * 0-2 gravity direction (unit mean reading, zeros if no reading), 3 turn
 * (radians between the unit mean of the first and last fifth), 4-9 per axis
 * x, y, z: highest then lowest running velocity sum((r - mean) * 0.01 s). */
static void features_v2_extra(const float *rows, uint32_t num_rows,
			      float *features)
{
	double mean[3];
	mean_rows(rows, 0, num_rows, mean);

	double gravity[3] = {0.0, 0.0, 0.0};
	(void)unit3(mean, gravity);

	uint32_t edge = num_rows / 5;
	if (edge < 1) {
		edge = 1;
	}
	double start_mean[3], end_mean[3], start[3], end[3];
	mean_rows(rows, 0, edge, start_mean);
	mean_rows(rows, num_rows - edge, edge, end_mean);
	double turn = 0.0;
	if (unit3(start_mean, start) && unit3(end_mean, end)) {
		double cosine = start[0] * end[0] + start[1] * end[1] + start[2] * end[2];
		if (cosine > 1.0) cosine = 1.0;
		if (cosine < -1.0) cosine = -1.0;
		turn = acos(cosine);
	}

	int idx = 0;
	for (int a = 0; a < 3; a++) features[idx++] = (float)gravity[a];
	features[idx++] = (float)turn;

	for (int a = 0; a < 3; a++) {
		double velocity = 0.0, highest = 0.0, lowest = 0.0;
		for (uint32_t r = 0; r < num_rows; r++) {
			velocity += ((double)rows[r * 3 + a] - mean[a]) * V2_SECONDS_PER_ROW;
			if (velocity > highest) highest = velocity;
			if (velocity < lowest) lowest = velocity;
		}
		features[idx++] = (float)highest;
		features[idx++] = (float)lowest;
	}
}

bool model_infer_features(uint16_t featurization_version, const float *rows,
			  uint32_t num_rows, float duration_seconds,
			  float *scratch, float *features)
{
	if (num_rows == 0 || !rows || !scratch || !features) {
		return false;
	}
	switch (featurization_version) {
	case MODEL_INFER_FEATURIZATION_V1:
		features_v1(rows, num_rows, duration_seconds, scratch, features);
		return true;
	case MODEL_INFER_FEATURIZATION_V2:
		features_v1(rows, num_rows, duration_seconds, scratch, features);
		features_v2_extra(rows, num_rows, features + MODEL_INFER_FEATURE_COUNT_V1);
		return true;
	default:
		return false;
	}
}

/* --- inference ----------------------------------------------------------- */

int model_infer_predict(const model_infer_t *model, const float *features,
			float *probs)
{
	float x[MODEL_INFER_MAX_INPUT];
	for (uint16_t i = 0; i < model->input_count; i++) {
		x[i] = (features[i] - model->means[i]) / model->scales[i];
	}

	float hidden[MODEL_INFER_MAX_HIDDEN];
	for (uint16_t h = 0; h < model->hidden_count; h++) {
		float acc = model->b1[h];
		for (uint16_t i = 0; i < model->input_count; i++) {
			acc += x[i] * model->w1[i * model->hidden_count + h];
		}
		hidden[h] = tanhf(acc);
	}

	float logits[MODEL_INFER_MAX_LABELS];
	float max_logit = -INFINITY;
	for (uint16_t c = 0; c < model->label_count; c++) {
		float acc = model->b2[c];
		for (uint16_t h = 0; h < model->hidden_count; h++) {
			acc += hidden[h] * model->w2[h * model->label_count + c];
		}
		logits[c] = acc;
		if (acc > max_logit) max_logit = acc;
	}

	float total = 0.0f;
	for (uint16_t c = 0; c < model->label_count; c++) {
		float shifted = logits[c] - max_logit;
		if (shifted < -60.0f) shifted = -60.0f;
		if (shifted > 60.0f) shifted = 60.0f;
		probs[c] = expf(shifted);
		total += probs[c];
	}

	int best = 0;
	for (uint16_t c = 0; c < model->label_count; c++) {
		probs[c] = total > 0.0f ? probs[c] / total : 1.0f / model->label_count;
		if (probs[c] > probs[best]) best = c;
	}
	return best;
}
