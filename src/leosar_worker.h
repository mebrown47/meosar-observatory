// Copyright (c) 2026 Mike Brown
// SPDX-License-Identifier: GPL-3.0-or-later
// Concurrent Cospas-Sarsat LEOSAR 1544.5 MHz 2400 bps PDS worker for meosar-rx.
// Runs on a dedicated low-CPU pthread fed from the same SDR stream, writing daily
// DIR/leosar-YYYY-MM-DD.jsonl records compatible with leosar-observatory.
#ifndef LEOSAR_WORKER_H
#define LEOSAR_WORKER_H

#include "dsp.h"
#include <stddef.h>

typedef struct leosar_worker leosar_worker_t;

typedef struct {
	const char *archive_dir;   // required: directory for daily leosar-YYYY-MM-DD.jsonl
	double fs;                 // input SDR sample rate (Hz)
	double center_hz;          // input SDR centre frequency (Hz)
	double downlink_hz;        // target LEOSAR downlink frequency (Hz), default 1544.5e6
	double dc_notch_hz;        // < 0: auto (400 Hz when |downlink-center| < 1 kHz, else 0)
	int chase_L;               // Chase-II soft BCH order (default 8)
	int live;                  // 1: live SDR (wall-clock UTC, non-blocking push), 0: file
	double start_ms;           // epoch ms of input sample 0 (for offline files)
	double start_offset_s;     // --start skip offset in seconds (for offline files)
} leosar_worker_cfg_t;

// Validate archive_dir, allocate channeliser/demod/ring buffer, and start worker thread.
// Returns NULL on invalid configuration (with error message on stderr).
leosar_worker_t *leosar_worker_new(const leosar_worker_cfg_t *cfg);

// Push full-rate input IQ samples from reader thread.
// Decimates to ~125 kS/s and enqueues into the worker's ring buffer.
// Never blocks in live mode (drops LEOSAR samples rather than stalling MEOSAR).
void leosar_worker_push(leosar_worker_t *w, const cf_t *xin, size_t n);

// Lock-free live counters for periodic status reporting.
void leosar_worker_stats(const leosar_worker_t *w, long long *msgs_ok, long long *blocks_ok, long long *dropped);

// Signal EOF, drain remaining buffered samples, join worker thread, close archive, and free.
void leosar_worker_finish(leosar_worker_t *w);

#endif
