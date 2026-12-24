/*
 * Copyright (c) 2025-2026 Detect Labs
 * SPDX-License-Identifier: MIT
 *
 * Host-side parity test for the portable C99 inference engine.
 *
 * Builds runtime/model_infer.c with any C99 compiler (no Zephyr) and verifies
 * featurization + inference parity against the golden vectors in
 * tests/firmware_goldens.h.
 *
 *   cc -std=c99 -O2 -Wall -Wextra -Werror -Iruntime tests/test_infer.c runtime/model_infer.c -lm -o test_infer
 *   ./test_infer
 *
 * Parity contract (docs/model-blob-v1.md §3): per-class probability within
 * 1e-3 and identical argmax; extracted features within 2e-3 absolute
 * (float32 device vs float64 reference). Checked for featurization v1 (52
 * features) and v2 (62 features).
 */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "model_infer.h"
#include "firmware_goldens.h"

#define PROB_TOL 1e-3f
#define FEATURE_TOL 2e-3f

static int failures;

static void check(int cond, const char *msg)
{
	if (!cond) {
		printf("FAIL: %s\n", msg);
		failures++;
	}
}

/* One featurization version's goldens. The feature arrays are row-major
 * [case][feature_count]. */
struct version_goldens {
	const char *name;
	uint16_t featurization;
	int feature_count;
	const unsigned char *blob;
	unsigned int blob_len;
	const float *infer_features;
	const float (*infer_probs)[GOLDEN_LABEL_COUNT];
	const float *window_features;
};

static void check_version(const struct version_goldens *g)
{
	char m[128];
	model_infer_t model;
	model_infer_status_t st = model_infer_parse(g->blob, g->blob_len, &model);
	snprintf(m, sizeof(m), "%s blob parses (status %d)", g->name, st);
	check(st == MODEL_INFER_OK, m);
	if (st != MODEL_INFER_OK) {
		return;
	}

	snprintf(m, sizeof(m), "%s featurization_version == %u", g->name, g->featurization);
	check(model.featurization_version == g->featurization, m);
	snprintf(m, sizeof(m), "%s input_count == %d", g->name, g->feature_count);
	check(model.input_count == g->feature_count, m);
	check(model_infer_feature_count(model.featurization_version) == model.input_count,
	      "input_count matches the version's feature count");
	check(model.label_count == GOLDEN_LABEL_COUNT, "label_count matches");
	check(model.window_points == GOLDEN_WINDOW_POINTS, "window_points matches");
	for (int c = 0; c < GOLDEN_LABEL_COUNT; c++) {
		check(strcmp(model.labels[c], golden_labels[c]) == 0, "label string matches");
	}

	/* Inference path: features -> probabilities. */
	for (int k = 0; k < GOLDEN_INFER_CASES; k++) {
		float probs[MODEL_INFER_MAX_LABELS];
		int best = model_infer_predict(&model, g->infer_features + k * g->feature_count,
					       probs);

		int expected_best = 0;
		for (int c = 1; c < GOLDEN_LABEL_COUNT; c++) {
			if (g->infer_probs[k][c] > g->infer_probs[k][expected_best]) {
				expected_best = c;
			}
		}
		snprintf(m, sizeof(m), "%s infer case %d argmax", g->name, k);
		check(best == expected_best, m);
		for (int c = 0; c < GOLDEN_LABEL_COUNT; c++) {
			float d = fabsf(probs[c] - g->infer_probs[k][c]);
			snprintf(m, sizeof(m), "%s infer case %d prob[%d] (d=%.2e)", g->name, k, c, d);
			check(d <= PROB_TOL, m);
		}
	}

	/* Feature path: raw window -> the version's features. */
	for (int k = 0; k < GOLDEN_FEATURE_CASES; k++) {
		float feats[MODEL_INFER_MAX_FEATURES];
		float axis_scratch[GOLDEN_WINDOW_POINTS];
		int ok = model_infer_features(model.featurization_version, golden_windows[k],
					      GOLDEN_WINDOW_POINTS,
					      (float)GOLDEN_WINDOW_POINTS / 100.0f,
					      axis_scratch, feats);
		snprintf(m, sizeof(m), "%s feature extraction runs", g->name);
		check(ok, m);
		float worst = 0.0f;
		for (int i = 0; i < g->feature_count; i++) {
			float want = g->window_features[k * g->feature_count + i];
			float d = fabsf(feats[i] - want);
			if (d > worst) worst = d;
			snprintf(m, sizeof(m), "%s feature case %d f[%d] (got %.5f want %.5f d=%.2e)",
				 g->name, k, i, feats[i], want, d);
			check(d <= FEATURE_TOL, m);
		}
		printf("%s window %d: %d features, max |d| = %.2e\n", g->name, k,
		       g->feature_count, worst);
	}
}

/* Copy `blob`, overwrite the featurization field (header bytes 6-7, u16 LE;
 * outside the CRC, which covers bytes 12..end) and parse. */
static model_infer_status_t parse_with_featurization(const unsigned char *blob,
						     unsigned int len,
						     uint16_t featurization)
{
	static unsigned char buf[sizeof(golden_blob_v2) > sizeof(golden_blob)
					 ? sizeof(golden_blob_v2)
					 : sizeof(golden_blob)];
	static model_infer_t tmp;
	memcpy(buf, blob, len);
	buf[6] = (unsigned char)(featurization & 0xFF);
	buf[7] = (unsigned char)(featurization >> 8);
	return model_infer_parse(buf, len, &tmp);
}

int main(void)
{
	const struct version_goldens v1 = {
		"v1", MODEL_INFER_FEATURIZATION_V1, GOLDEN_FEATURE_COUNT,
		golden_blob, golden_blob_len,
		&golden_infer_features[0][0], golden_infer_probs, &golden_features[0][0],
	};
	const struct version_goldens v2 = {
		"v2", MODEL_INFER_FEATURIZATION_V2, GOLDEN_V2_FEATURE_COUNT,
		golden_blob_v2, golden_blob_v2_len,
		&golden_v2_infer_features[0][0], golden_v2_infer_probs, &golden_features_v2[0][0],
	};
	check(GOLDEN_FEATURE_COUNT == MODEL_INFER_FEATURE_COUNT_V1, "v1 count is 52");
	check(GOLDEN_V2_FEATURE_COUNT == MODEL_INFER_FEATURE_COUNT_V2, "v2 count is 62");
	check_version(&v1);
	check_version(&v2);

	/* Corruption is rejected. */
	unsigned char bad[sizeof(golden_blob)];
	memcpy(bad, golden_blob, golden_blob_len);
	bad[40] ^= 0xFF;
	model_infer_t tmp;
	check(model_infer_parse(bad, golden_blob_len, &tmp) == MODEL_INFER_ERR_CRC,
	      "CRC corruption rejected");
	bad[0] = 0x00;
	check(model_infer_parse(bad, golden_blob_len, &tmp) == MODEL_INFER_ERR_MAGIC,
	      "bad magic rejected");

	/* The featurization patch alone keeps a blob valid ... */
	check(parse_with_featurization(golden_blob, golden_blob_len, 1) == MODEL_INFER_OK,
	      "v1 blob re-stamped v1 still parses");
	check(parse_with_featurization(golden_blob_v2, golden_blob_v2_len, 2) == MODEL_INFER_OK,
	      "v2 blob re-stamped v2 still parses");
	/* ... so these rejections are the input-count / version rules. */
	check(parse_with_featurization(golden_blob, golden_blob_len, 2) ==
		      MODEL_INFER_ERR_INPUT_COUNT,
	      "v2 claim with 52 inputs rejected");
	check(parse_with_featurization(golden_blob_v2, golden_blob_v2_len, 1) ==
		      MODEL_INFER_ERR_INPUT_COUNT,
	      "v1 claim with 62 inputs rejected");
	check(parse_with_featurization(golden_blob, golden_blob_len, 3) ==
		      MODEL_INFER_ERR_FEATURIZATION_VERSION,
	      "unknown featurization 3 rejected (52 inputs)");
	check(parse_with_featurization(golden_blob_v2, golden_blob_v2_len, 3) ==
		      MODEL_INFER_ERR_FEATURIZATION_VERSION,
	      "unknown featurization 3 rejected (62 inputs)");
	check(parse_with_featurization(golden_blob, golden_blob_len, 0) ==
		      MODEL_INFER_ERR_FEATURIZATION_VERSION,
	      "featurization 0 rejected");

	/* v2 starts with exactly v1's 52 numbers (v1 output unchanged). */
	for (int k = 0; k < GOLDEN_FEATURE_CASES; k++) {
		float f1[MODEL_INFER_MAX_FEATURES], f2[MODEL_INFER_MAX_FEATURES];
		float axis_scratch[GOLDEN_WINDOW_POINTS];
		float duration = (float)GOLDEN_WINDOW_POINTS / 100.0f;
		model_infer_features(MODEL_INFER_FEATURIZATION_V1, golden_windows[k],
				     GOLDEN_WINDOW_POINTS, duration, axis_scratch, f1);
		model_infer_features(MODEL_INFER_FEATURIZATION_V2, golden_windows[k],
				     GOLDEN_WINDOW_POINTS, duration, axis_scratch, f2);
		check(memcmp(f1, f2, sizeof(float) * MODEL_INFER_FEATURE_COUNT_V1) == 0,
		      "v2 prefix is bit-identical to v1");
	}

	/* Bad feature requests are refused. */
	float feat_out[MODEL_INFER_MAX_FEATURES];
	float axis_ws[GOLDEN_WINDOW_POINTS];
	check(!model_infer_features(3, golden_windows[0], GOLDEN_WINDOW_POINTS, 5.0f, axis_ws,
				    feat_out),
	      "features for unknown version refused");
	check(!model_infer_features(MODEL_INFER_FEATURIZATION_V2, golden_windows[0], 0, 5.0f,
				    axis_ws, feat_out),
	      "features for empty window refused");
	check(!model_infer_features(MODEL_INFER_FEATURIZATION_V2, golden_windows[0],
				    GOLDEN_WINDOW_POINTS, 5.0f, NULL, feat_out),
	      "features without scratch workspace refused");

	/* Quickselect median edge cases: odd/even sizes, reverse-sorted, all-equal. */
	{
		const float odd_rows[5 * 3] = {
			5.0f, 0.0f, 0.0f,
			4.0f, 0.0f, 0.0f,
			3.0f, 0.0f, 0.0f,
			2.0f, 0.0f, 0.0f,
			1.0f, 0.0f, 0.0f,
		};
		float f_edge[MODEL_INFER_MAX_FEATURES];
		float ws_edge[5];
		check(model_infer_features(MODEL_INFER_FEATURIZATION_V1, odd_rows, 5, 0.05f,
					   ws_edge, f_edge),
		      "odd reverse-sorted window succeeds");
		check(fabsf(f_edge[2] - log1pf(2.0f)) < 1e-5f,
		      "odd median selects exact middle element");

		const float even_rows[4 * 3] = {
			10.0f, 5.0f, 5.0f,
			2.0f,  5.0f, 5.0f,
			4.0f,  5.0f, 5.0f,
			2.0f,  5.0f, 5.0f,
		};
		check(model_infer_features(MODEL_INFER_FEATURIZATION_V1, even_rows, 4, 0.04f,
					   ws_edge, f_edge),
		      "even duplicate window succeeds");
		check(fabsf(f_edge[2] - log1pf(7.0f)) < 1e-5f,
		      "even median averages lower and upper middle elements");

		const float one_row[3] = {1.5f, -2.5f, 9.8f};
		check(model_infer_features(MODEL_INFER_FEATURIZATION_V1, one_row, 1, 0.01f,
					   ws_edge, f_edge),
		      "single-row window succeeds");
		check(fabsf(f_edge[0]) < 1e-6f, "single-row centered_rms is 0");
	}

	/* Helper: recompute CRC-32 (IEEE 802.3) over bytes 12..len and write at 8..11. */
	{
		unsigned char mut[sizeof(golden_blob) + 64];
		model_infer_t parsed;

		#define RESTAMP_CRC(buf, blen) do { \
			uint32_t _c = 0xFFFFFFFFu; \
			for (size_t _i = 12; _i < (blen); _i++) { \
				_c ^= (buf)[_i]; \
				for (int _b = 0; _b < 8; _b++) \
					_c = (_c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(_c & 1u))); \
			} \
			_c = ~_c; \
			(buf)[8] = (unsigned char)(_c & 0xFFu); \
			(buf)[9] = (unsigned char)((_c >> 8) & 0xFFu); \
			(buf)[10] = (unsigned char)((_c >> 16) & 0xFFu); \
			(buf)[11] = (unsigned char)((_c >> 24) & 0xFFu); \
		} while (0)

		memcpy(mut, golden_blob, golden_blob_len);
		mut[20] = mut[21] = mut[22] = mut[23] = 0;
		RESTAMP_CRC(mut, golden_blob_len);
		check(model_infer_parse(mut, golden_blob_len, &parsed) == MODEL_INFER_ERR_CAPS,
		      "window_points == 0 rejected");

		memcpy(mut, golden_blob, golden_blob_len);
		mut[20] = (unsigned char)(1001 & 0xFF);
		mut[21] = (unsigned char)((1001 >> 8) & 0xFF);
		mut[22] = mut[23] = 0;
		RESTAMP_CRC(mut, golden_blob_len);
		check(model_infer_parse(mut, golden_blob_len, &parsed) == MODEL_INFER_ERR_CAPS,
		      "window_points > 1000 rejected");

		memcpy(mut, golden_blob, golden_blob_len);
		mut[24] = 1;
		RESTAMP_CRC(mut, golden_blob_len);
		check(model_infer_parse(mut, golden_blob_len, &parsed) == MODEL_INFER_ERR_CAPS,
		      "non-zero reserved rejected");

		size_t floats_off = 28;
		for (int i = 0; i < GOLDEN_LABEL_COUNT; i++) {
			floats_off += 1 + golden_blob[floats_off];
		}

		size_t scales_off = floats_off + 4 * GOLDEN_FEATURE_COUNT;
		memcpy(mut, golden_blob, golden_blob_len);
		mut[scales_off] = mut[scales_off + 1] = mut[scales_off + 2] = mut[scales_off + 3] = 0;
		RESTAMP_CRC(mut, golden_blob_len);
		check(model_infer_parse(mut, golden_blob_len, &parsed) == MODEL_INFER_ERR_VALUES,
		      "zero scale rejected");

		memcpy(mut, golden_blob, golden_blob_len);
		mut[floats_off] = 0x00;
		mut[floats_off + 1] = 0x00;
		mut[floats_off + 2] = 0xC0;
		mut[floats_off + 3] = 0x7F;
		RESTAMP_CRC(mut, golden_blob_len);
		check(model_infer_parse(mut, golden_blob_len, &parsed) == MODEL_INFER_ERR_VALUES,
		      "NaN float rejected");

		const char *long_label = "a_very_long_user_label_exceeding_32_utf8_bytes";
		size_t long_len = strlen(long_label);
		size_t old_first_len = golden_blob[28];
		size_t new_len = golden_blob_len - old_first_len + long_len;
		memcpy(mut, golden_blob, 28);
		mut[28] = (unsigned char)long_len;
		memcpy(mut + 29, long_label, long_len);
		memcpy(mut + 29 + long_len, golden_blob + 29 + old_first_len,
		       golden_blob_len - (29 + old_first_len));
		RESTAMP_CRC(mut, new_len);
		check(model_infer_parse(mut, new_len, &parsed) == MODEL_INFER_OK,
		      "label > 32 bytes parses cleanly");
		check(strlen(parsed.labels[0]) == MODEL_INFER_MAX_LABEL_LEN,
		      "long label truncated to 32 bytes in debug buffer");
		check(strncmp(parsed.labels[0], long_label, MODEL_INFER_MAX_LABEL_LEN) == 0,
		      "long label prefix preserved");
		check(strcmp(parsed.labels[1], golden_labels[1]) == 0,
		      "subsequent label intact after long label");

		#undef RESTAMP_CRC
	}

	if (failures == 0) {
		printf("OK: all parity checks passed\n");
		return 0;
	}
	printf("%d check(s) failed\n", failures);
	return 1;
}
