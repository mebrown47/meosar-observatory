// SPDX-License-Identifier: GPL-3.0-or-later
// High-dynamics 1544.5 MHz LEOSAR residual-carrier + 2400 bps Biphase-L PDS demodulator.
#ifndef LEOSAR_LEO_DEMOD_H
#define LEOSAR_LEO_DEMOD_H

#include "dsp.h"
#include "pds.h"
#include <stdint.h>

typedef struct {
	double sample_time_s;      // seconds since stream start
	int carrier_locked;        // 1 if Type-III residual-carrier PLL is locked
	int pds_locked;            // 1 if 0x42BB1F 600-bit PDS framing is locked
	double doppler_hz;         // tracked residual-carrier offset from nominal 1544.5 MHz (Hz)
	double doppler_rate_hz_s;  // tracked Doppler rate (Hz/s)
	double cn0_dbhz;           // residual-carrier C/N0 (dB-Hz)
	double ebn0_db;            // estimated PDS Biphase-L Eb/N0 (dB)
	double mod_idx_rad;        // estimated PDS phase modulation index (rad)
	double bit_rate_hz;        // tracked Biphase-L bit rate (bps)
	long long blocks_ok;
	long long msgs_ok;
	long long msgs_fail;
	long long slots_idle;
	long long slots_hk;
} leo_telemetry_t;

typedef void (*leo_msg_cb)(const pds_msg_t *msg, const leo_telemetry_t *tel, void *ctx);
typedef void (*leo_tel_cb)(const leo_telemetry_t *tel, void *ctx);

typedef struct {
	double fs;                 // working complex baseband sample rate (Hz), e.g. 125000
	double max_doppler_hz;     // acquisition search half-span (Hz), default 45000
	double dc_notch_hz;        // optional DC notch half-width (Hz) when center == downlink, default 0
	double acq_snr_db;         // FFT peak-to-mean-noise threshold (dB) in ~45 Hz ENBW, default 12.0
	double pll_bw_hz;          // steady-state Type-III PLL noise bandwidth (Hz), default 35.0
	double tel_interval_s;     // telemetry callback period when locked (s), default 1.0
	double tel_idle_s;         // telemetry callback period when unlocked (s), default 5.0
	int chase_L;               // Chase-II order for FGB soft BCH decoding, default 8
	leo_msg_cb on_msg;
	leo_tel_cb on_tel;
	void *cb_ctx;
} leo_demod_cfg_t;

typedef struct leo_demod leo_demod_t;

leo_demod_t *leo_demod_new(const leo_demod_cfg_t *cfg);
void leo_demod_push(leo_demod_t *d, const cf_t *x, size_t n);
void leo_demod_get_telemetry(const leo_demod_t *d, leo_telemetry_t *out);
void leo_demod_free(leo_demod_t *d);

#endif
