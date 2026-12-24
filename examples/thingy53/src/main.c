/*
 * Copyright (c) 2025-2026 Detect Labs
 * SPDX-License-Identifier: MIT
 *
 * Minimal Nordic Thingy:53 starter firmware for Detect Edge DTM1 models.
 *
 * Architecture:
 *  - Accelerometer sampling thread (priority 5) reads ADXL362 at the model's
 *    sample rate (100 Hz) paced by an absolute Zephyr k_timer, while running
 *    ADXL362 internally at 400 Hz ODR for clean anti-aliasing and zero stale
 *    reads.
 *  - Every INFERENCE_STRIDE_SAMPLES (100 = 1 Hz), the sliding window is copied
 *    into a scratch buffer and scored on a lower-priority preemptible workqueue
 *    (priority 10) so inference never stalls sampling.
 *  - Every scored window invokes on_detection() — customize that function to
 *    drive BLE/Matter/Thread, GPIOs, relays, buzzers, or custom logging.
 */

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include <zephyr/device.h>
#include <zephyr/drivers/led.h>
#include <zephyr/drivers/sensor.h>
#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
#include <zephyr/pm/device.h>
#include <zephyr/pm/device_runtime.h>

#include "model_data.h"
#include "model_infer.h"

LOG_MODULE_REGISTER(detect_starter, LOG_LEVEL_INF);

/* Run inference every 100 new samples (~1 Hz at 100 Hz sample rate). */
#define INFERENCE_STRIDE_SAMPLES 100u

/* ADXL362 hardware ODR during active sampling: 400 Hz avoids stale duplicate
 * reads from RC clock drift and preserves sharp-impact bandwidth. */
#define ADXL362_ACTIVE_ODR_HZ 400

/* Thingy:53 PWM RGB LED indices (0 = red, 1 = green, 2 = blue). */
#define LED_RED   0u
#define LED_GREEN 1u
#define LED_BLUE  2u
#define LED_BRIGHTNESS_PCT 15u
#define LED_PULSE_MS       60

#define SAMPLING_STACK_SIZE  2048
#define SAMPLING_PRIORITY    5
#define INFERENCE_STACK_SIZE 4096
#define INFERENCE_PRIORITY   10 /* Preemptible, below sampling thread (5) */

static const struct device *const accel_dev = DEVICE_DT_GET(DT_ALIAS(accel0));
static const struct device *const led_dev =
	DEVICE_DT_GET_OR_NULL(DT_COMPAT_GET_ANY_STATUS_OKAY(pwm_leds));
static const struct device *const pwm_dev = DEVICE_DT_GET_OR_NULL(DT_NODELABEL(pwm0));

static model_infer_t g_model;

static struct k_mutex g_ring_lock;
static float g_ring[MODEL_INFER_MAX_WINDOW * 3];
static uint32_t g_ring_head;
static uint32_t g_ring_count;
static uint32_t g_since_last;
static bool g_first_window_fired;

static float g_window_scratch[MODEL_INFER_MAX_WINDOW * 3];
static float g_axis_scratch[MODEL_INFER_MAX_WINDOW];
static float g_features[MODEL_INFER_MAX_FEATURES];
static float g_probs[MODEL_INFER_MAX_LABELS];

K_THREAD_STACK_DEFINE(sampling_stack, SAMPLING_STACK_SIZE);
static struct k_thread sampling_thread;
K_TIMER_DEFINE(sampling_timer, NULL, NULL);

K_THREAD_STACK_DEFINE(inference_workq_stack, INFERENCE_STACK_SIZE);
static struct k_work_q inference_workq;
static struct k_work inference_work;

static void led_pulse(uint32_t led_index, int32_t duration_ms)
{
	if (!led_dev || !device_is_ready(led_dev)) {
		return;
	}

	bool pm_resumed = false;
	if (pwm_dev && device_is_ready(pwm_dev) && pm_device_runtime_is_enabled(pwm_dev)) {
		if (pm_device_runtime_get(pwm_dev) == 0) {
			pm_resumed = true;
		}
	}

	(void)led_set_brightness(led_dev, led_index, LED_BRIGHTNESS_PCT);
	k_msleep(duration_ms);
	(void)led_off(led_dev, led_index);

	if (pm_resumed) {
		(void)pm_device_runtime_put(pwm_dev);
	}
}

/*
 * Customize this hook for your application!
 *
 * Called once per scored inference window (~1 Hz) on the inference workqueue.
 * - label_index: winning class index (0..label_count - 1)
 * - label:       UTF-8 class name (null-terminated)
 * - confidence:  softmax probability of winning class [0.0, 1.0]
 * - probs:       full probability vector of length label_count
 */
static void on_detection(int label_index, const char *label, float confidence,
			 const float *probs, uint16_t label_count)
{
	ARG_UNUSED(probs);
	ARG_UNUSED(label_count);

	int pct = (int)(confidence * 100.0f + 0.5f);
	LOG_INF("Detection: [%d] %s (%d%%)", label_index, label, pct);

	/* Example feedback: pulse green for non-background classes (when
	 * confidence >= 60%), otherwise pulse dim blue on background/other. */
	if (strcmp(label, "other") != 0 && strcmp(label, "idle") != 0 &&
	    strcmp(label, "stationary") != 0 && confidence >= 0.60f) {
		led_pulse(LED_GREEN, LED_PULSE_MS);
	} else {
		led_pulse(LED_BLUE, 25);
	}
}

static void inference_work_handler(struct k_work *work)
{
	ARG_UNUSED(work);

	const uint32_t window_points = g_model.window_points;
	bool ready = false;

	k_mutex_lock(&g_ring_lock, K_FOREVER);
	if (g_ring_count >= window_points) {
		uint32_t start = (g_ring_head + MODEL_INFER_MAX_WINDOW - window_points) %
				 MODEL_INFER_MAX_WINDOW;
		for (uint32_t i = 0; i < window_points; i++) {
			uint32_t src = (start + i) % MODEL_INFER_MAX_WINDOW;
			g_window_scratch[i * 3 + 0] = g_ring[src * 3 + 0];
			g_window_scratch[i * 3 + 1] = g_ring[src * 3 + 1];
			g_window_scratch[i * 3 + 2] = g_ring[src * 3 + 2];
		}
		ready = true;
	}
	k_mutex_unlock(&g_ring_lock);

	if (!ready) {
		return;
	}

	float duration_s = g_model.sample_rate_hz > 0
				   ? (float)window_points / (float)g_model.sample_rate_hz
				   : (float)window_points / 100.0f;

	if (!model_infer_features(g_model.featurization_version, g_window_scratch, window_points,
				  duration_s, g_axis_scratch, g_features)) {
		LOG_ERR("Feature extraction failed");
		return;
	}

	int best = model_infer_predict(&g_model, g_features, g_probs);
	if (best >= 0 && best < g_model.label_count) {
		on_detection(best, g_model.labels[best], g_probs[best], g_probs,
			     g_model.label_count);
	}
}

static void sampling_thread_entry(void *p1, void *p2, void *p3)
{
	ARG_UNUSED(p1);
	ARG_UNUSED(p2);
	ARG_UNUSED(p3);

	const uint16_t rate_hz = g_model.sample_rate_hz > 0 ? g_model.sample_rate_hz : 100u;
	const uint32_t period_us = 1000000u / rate_hz;

	LOG_INF("Sampling ADXL362 at %u Hz (window=%u samples, stride=%u)", rate_hz,
		g_model.window_points, INFERENCE_STRIDE_SAMPLES);

	k_timer_start(&sampling_timer, K_USEC(period_us), K_USEC(period_us));

	while (true) {
		(void)k_timer_status_sync(&sampling_timer);

		struct sensor_value raw[3];
		if (sensor_sample_fetch(accel_dev) < 0 ||
		    sensor_channel_get(accel_dev, SENSOR_CHAN_ACCEL_XYZ, raw) < 0) {
			LOG_WRN("Failed to read ADXL362");
			continue;
		}

		float x = (float)sensor_value_to_double(&raw[0]);
		float y = (float)sensor_value_to_double(&raw[1]);
		float z = (float)sensor_value_to_double(&raw[2]);

		bool submit = false;
		k_mutex_lock(&g_ring_lock, K_FOREVER);
		g_ring[g_ring_head * 3 + 0] = x;
		g_ring[g_ring_head * 3 + 1] = y;
		g_ring[g_ring_head * 3 + 2] = z;
		g_ring_head = (g_ring_head + 1u) % MODEL_INFER_MAX_WINDOW;
		if (g_ring_count < MODEL_INFER_MAX_WINDOW) {
			g_ring_count++;
		}
		if (g_ring_count >= g_model.window_points) {
			if (!g_first_window_fired) {
				g_first_window_fired = true;
				g_since_last = 0;
				submit = true;
			} else {
				g_since_last++;
				if (g_since_last >= INFERENCE_STRIDE_SAMPLES) {
					g_since_last = 0;
					submit = true;
				}
			}
		}
		k_mutex_unlock(&g_ring_lock);

		if (submit) {
			(void)k_work_submit_to_queue(&inference_workq, &inference_work);
		}
	}
}

int main(void)
{
	LOG_INF("Detect Edge Thingy:53 starter booting");

	model_infer_status_t st = model_infer_parse(detect_model_blob, detect_model_blob_len,
						    &g_model);
	if (st != MODEL_INFER_OK) {
		LOG_ERR("Invalid embedded DTM1 model blob (status %d)", (int)st);
		led_pulse(LED_RED, 500);
		return -EINVAL;
	}

	LOG_INF("Loaded model: featurization=v%u labels=%u window=%u@%uHz crc=0x%08x",
		g_model.featurization_version, g_model.label_count, g_model.window_points,
		g_model.sample_rate_hz, g_model.payload_crc32);
	for (uint16_t i = 0; i < g_model.label_count; i++) {
		LOG_INF("  label[%u] = %s", i, g_model.labels[i]);
	}

	if (!device_is_ready(accel_dev)) {
		LOG_ERR("Accelerometer device %s not ready", accel_dev->name);
		led_pulse(LED_RED, 500);
		return -ENODEV;
	}

	struct sensor_value odr = {.val1 = ADXL362_ACTIVE_ODR_HZ, .val2 = 0};
	int err = sensor_attr_set(accel_dev, SENSOR_CHAN_ACCEL_XYZ,
				  SENSOR_ATTR_SAMPLING_FREQUENCY, &odr);
	if (err < 0) {
		LOG_WRN("Could not set ADXL362 ODR to %d Hz (err %d); continuing with default",
			ADXL362_ACTIVE_ODR_HZ, err);
	}
	/* Allow ADXL362 filter to settle after ODR change. */
	k_msleep(20);

	k_mutex_init(&g_ring_lock);
	k_work_queue_init(&inference_workq);
	k_work_queue_start(&inference_workq, inference_workq_stack,
			   K_THREAD_STACK_SIZEOF(inference_workq_stack), INFERENCE_PRIORITY, NULL);
	k_thread_name_set(&inference_workq.thread, "detect_infer");
	k_work_init(&inference_work, inference_work_handler);

	k_tid_t tid = k_thread_create(&sampling_thread, sampling_stack,
				      K_THREAD_STACK_SIZEOF(sampling_stack), sampling_thread_entry,
				      NULL, NULL, NULL, SAMPLING_PRIORITY, 0, K_NO_WAIT);
	k_thread_name_set(tid, "detect_sample");

	/* Brief boot confirmation pulse. */
	led_pulse(LED_BLUE, 80);

	while (true) {
		k_sleep(K_SECONDS(60));
	}
	return 0;
}
