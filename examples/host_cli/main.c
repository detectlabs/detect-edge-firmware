/*
 * Copyright (c) 2025-2026 Detect Labs
 * SPDX-License-Identifier: MIT
 *
 * Host CLI example for running any Detect Edge DTM1 model blob against a
 * CSV accelerometer recording (x,y,z in m/s^2, optional leading timestamp
 * column and optional header row).
 *
 * Build:
 *   cc -std=c99 -O2 -Wall -Wextra -Werror -Iruntime examples/host_cli/main.c runtime/model_infer.c -lm -o detect_cli
 *
 * Run:
 *   ./detect_cli model.bin examples/host_cli/sample_recording.csv [--stride 100]
 */

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_infer.h"

#define MAX_BLOB_BYTES (64u * 1024u)
#define DEFAULT_STRIDE 100u

static const char *status_name(model_infer_status_t st)
{
	switch (st) {
	case MODEL_INFER_OK:
		return "OK";
	case MODEL_INFER_ERR_SIZE:
		return "ERR_SIZE";
	case MODEL_INFER_ERR_MAGIC:
		return "ERR_MAGIC";
	case MODEL_INFER_ERR_FORMAT_VERSION:
		return "ERR_FORMAT_VERSION";
	case MODEL_INFER_ERR_FEATURIZATION_VERSION:
		return "ERR_FEATURIZATION_VERSION";
	case MODEL_INFER_ERR_CAPS:
		return "ERR_CAPS";
	case MODEL_INFER_ERR_CRC:
		return "ERR_CRC";
	case MODEL_INFER_ERR_INPUT_COUNT:
		return "ERR_INPUT_COUNT";
	case MODEL_INFER_ERR_VALUES:
		return "ERR_VALUES";
	default:
		return "ERR_UNKNOWN";
	}
}

static size_t read_file_bytes(const char *path, uint8_t *buf, size_t cap)
{
	FILE *f = fopen(path, "rb");
	if (!f) {
		fprintf(stderr, "error: cannot open '%s': %s\n", path, strerror(errno));
		return 0;
	}
	size_t n = fread(buf, 1, cap, f);
	int extra = fgetc(f);
	fclose(f);
	if (extra != EOF) {
		fprintf(stderr, "error: '%s' exceeds %u-byte limit\n", path, (unsigned)cap);
		return 0;
	}
	if (n == 0) {
		fprintf(stderr, "error: '%s' is empty\n", path);
	}
	return n;
}

static int parse_csv_xyz(const char *line, float out_xyz[3])
{
	float cols[4];
	int count = 0;
	const char *p = line;

	while (*p != '\0' && count < 4) {
		char *end = NULL;
		float val = strtof(p, &end);
		if (end == p) {
			return 0;
		}
		cols[count++] = val;
		p = end;
		while (*p == ' ' || *p == '\t') {
			p++;
		}
		if (*p == ',') {
			p++;
		} else if (*p == '\r' || *p == '\n' || *p == '\0') {
			break;
		} else {
			return 0;
		}
	}

	if (count == 3) {
		out_xyz[0] = cols[0];
		out_xyz[1] = cols[1];
		out_xyz[2] = cols[2];
		return 1;
	}
	if (count == 4) {
		/* Accept timestamp,x,y,z as well as x,y,z. */
		out_xyz[0] = cols[1];
		out_xyz[1] = cols[2];
		out_xyz[2] = cols[3];
		return 1;
	}
	return 0;
}

int main(int argc, char **argv)
{
	if (argc < 3 || argc > 5) {
		fprintf(stderr, "Usage: %s <model.bin> <recording.csv> [--stride N]\n", argv[0]);
		return 2;
	}

	uint32_t stride = DEFAULT_STRIDE;
	if (argc == 5 && strcmp(argv[3], "--stride") == 0) {
		unsigned long parsed = strtoul(argv[4], NULL, 10);
		if (parsed == 0 || parsed > MODEL_INFER_MAX_WINDOW) {
			fprintf(stderr, "error: --stride must be between 1 and %d\n",
				MODEL_INFER_MAX_WINDOW);
			return 2;
		}
		stride = (uint32_t)parsed;
	} else if (argc != 3) {
		fprintf(stderr, "Usage: %s <model.bin> <recording.csv> [--stride N]\n", argv[0]);
		return 2;
	}

	static uint8_t blob_buf[MAX_BLOB_BYTES];
	size_t blob_len = read_file_bytes(argv[1], blob_buf, sizeof(blob_buf));
	if (blob_len == 0) {
		return 1;
	}

	static model_infer_t model;
	model_infer_status_t st = model_infer_parse(blob_buf, blob_len, &model);
	if (st != MODEL_INFER_OK) {
		fprintf(stderr, "error: failed to parse model '%s': %s (%d)\n", argv[1],
			status_name(st), (int)st);
		return 1;
	}

	printf("Loaded model: format=v%u featurization=v%u (%u features) crc=0x%08x\n",
	       model.format_version, model.featurization_version, model.input_count,
	       model.payload_crc32);
	printf("Window: %u samples @ %u Hz (%.2f s) | Stride: %u samples | Labels:",
	       model.window_points, model.sample_rate_hz,
	       model.sample_rate_hz > 0 ? (double)model.window_points / model.sample_rate_hz : 0.0,
	       stride);
	for (uint16_t i = 0; i < model.label_count; i++) {
		printf(" [%u]=%s", i, model.labels[i]);
	}
	printf("\n");

	FILE *csv = fopen(argv[2], "r");
	if (!csv) {
		fprintf(stderr, "error: cannot open '%s': %s\n", argv[2], strerror(errno));
		return 1;
	}

	static float ring[MODEL_INFER_MAX_WINDOW * 3];
	static float linear[MODEL_INFER_MAX_WINDOW * 3];
	static float axis_scratch[MODEL_INFER_MAX_WINDOW];
	float features[MODEL_INFER_MAX_FEATURES];
	float probs[MODEL_INFER_MAX_LABELS];

	uint32_t ring_head = 0;
	uint32_t total_rows = 0;
	uint32_t since_last = 0;
	uint32_t windows_scored = 0;
	uint32_t class_counts[MODEL_INFER_MAX_LABELS];
	memset(class_counts, 0, sizeof(class_counts));

	const float duration_s =
		model.sample_rate_hz > 0 ? (float)model.window_points / (float)model.sample_rate_hz
					 : (float)model.window_points / 100.0f;

	char line[256];
	while (fgets(line, sizeof(line), csv) != NULL) {
		float xyz[3];
		if (!parse_csv_xyz(line, xyz)) {
			continue; /* Skip header or blank lines */
		}

		ring[ring_head * 3 + 0] = xyz[0];
		ring[ring_head * 3 + 1] = xyz[1];
		ring[ring_head * 3 + 2] = xyz[2];
		ring_head = (ring_head + 1u) % model.window_points;
		total_rows++;

		if (total_rows < model.window_points) {
			continue;
		}
		if (windows_scored > 0) {
			since_last++;
			if (since_last < stride) {
				continue;
			}
		}
		since_last = 0;

		/* Linearize oldest -> newest for feature extraction. */
		for (uint32_t i = 0; i < model.window_points; i++) {
			uint32_t src = (ring_head + i) % model.window_points;
			linear[i * 3 + 0] = ring[src * 3 + 0];
			linear[i * 3 + 1] = ring[src * 3 + 1];
			linear[i * 3 + 2] = ring[src * 3 + 2];
		}

		if (!model_infer_features(model.featurization_version, linear, model.window_points,
					  duration_s, axis_scratch, features)) {
			fprintf(stderr, "error: feature extraction failed at row %u\n", total_rows);
			fclose(csv);
			return 1;
		}

		int best = model_infer_predict(&model, features, probs);
		if (best < 0 || best >= model.label_count) {
			fprintf(stderr, "error: prediction returned invalid index %d\n", best);
			fclose(csv);
			return 1;
		}

		windows_scored++;
		class_counts[best]++;

		double end_s = model.sample_rate_hz > 0 ? (double)total_rows / model.sample_rate_hz
							: 0.0;
		printf("window #%u (t=%.2fs): %-16s %5.1f%%  [", windows_scored, end_s,
		       model.labels[best], (double)probs[best] * 100.0);
		for (uint16_t c = 0; c < model.label_count; c++) {
			printf("%s%s=%.1f%%", c > 0 ? ", " : "", model.labels[c],
			       (double)probs[c] * 100.0);
		}
		printf("]\n");
	}
	fclose(csv);

	if (windows_scored == 0) {
		fprintf(stderr,
			"error: recording has %u rows, fewer than model window_points (%u)\n",
			total_rows, model.window_points);
		return 1;
	}

	printf("Summary: %u samples -> %u window(s) scored:", total_rows, windows_scored);
	for (uint16_t c = 0; c < model.label_count; c++) {
		printf(" %s=%u", model.labels[c], class_counts[c]);
	}
	printf("\n");
	return 0;
}
