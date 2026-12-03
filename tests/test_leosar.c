// SPDX-License-Identifier: GPL-3.0-or-later
// End-to-end synthetic LEO pass tests for leosar-rx (C/S T.003 SARP-3 & Cospas SARP-2).
#include "fgb.h"
#include "leo_demod.h"
#include "pds.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_s = 0x9E3779B97F4A7C15ULL;
static double rand_u(void) {
	rng_s ^= rng_s >> 12;
	rng_s ^= rng_s << 25;
	rng_s ^= rng_s >> 27;
	return (double)(rng_s * 0x2545F4914F6CDD1DULL) * (1.0 / 18446744073709551616.0);
}
static double rand_n(void) {
	double u1 = fmax(rand_u(), 1e-12), u2 = rand_u();
	return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

typedef struct {
	int n_msgs;
	pds_msg_t last;
	int n_long, n_short, n_rt, n_pb, n_sarp3, n_cospas2;
	double max_f_err_hz;
	double last_cn0, last_ebn0, last_dop_err;
} test_obs_t;

static void on_test_msg(const pds_msg_t *m, const leo_telemetry_t *tel, void *vctx) {
	(void)tel;
	test_obs_t *o = (test_obs_t *)vctx;
	o->n_msgs++;
	o->last = *m;
	if (m->fgb.long_frame) o->n_long++; else o->n_short++;
	if (m->realtime) o->n_rt++; else o->n_pb++;
	if (m->kind == SARP_SARSAT_3) o->n_sarp3++;
	if (m->kind == SARP_COSPAS_2) o->n_cospas2++;
}

static void on_test_tel(const leo_telemetry_t *tel, void *vctx) {
	test_obs_t *o = (test_obs_t *)vctx;
	o->last_cn0 = tel->cn0_dbhz;
	o->last_ebn0 = tel->ebn0_db;
}

static void push_word_bits(uint8_t *bits, int *pos, uint32_t w) {
	for (int i = 23; i >= 0; i--) bits[(*pos)++] = (uint8_t)((w >> i) & 1u);
}

// Synthesize a 1544.5 MHz phase-modulated Biphase-L stream with realistic LEO Doppler ramp.
static void run_rf_pass_test(const char *label, int is_cospas, double cn0_total_dbhz,
                             double f_start_hz, double f_rate_hz_s, double bit_rate_hz,
                             double mod_idx, int invert_pol, int n_blocks,
                             int expect_min_msgs) {
	// Build two valid FGB frames (one long US 366, one short France 227)
	uint8_t fgb_long[FGB_BITS], fgb_short[FGB_BITS];
	int nl = fgb_build("8E3B56241C802A0000000000000000", fgb_long);
	int ns = fgb_build("1C70A21455000000000000", fgb_short);
	assert(nl == 144 && ns == 112);
	char hex_long[32], hex_short[32];
	fgb_hex(fgb_long, nl, hex_long);
	fgb_hex(fgb_short, ns, hex_short);

	uint8_t *tx_bits = malloc((size_t)(n_blocks * PDS_BITS));
	int nbits = 0;
	for (int b = 0; b < n_blocks; b++) {
		push_word_bits(tx_bits, &nbits, PDS_FRAME_SYNC);
		uint32_t s0[8], s1[8], s2[8];
		if (!is_cospas) {
			pds_encode_sarp3_slot(fgb_long, 1, 1, 0, 5, 30, 12345u + (uint32_t)(b * 50), -80000 + b * 1000, s0);
			pds_encode_sarp3_slot(fgb_short, 0, 0, 1, 3, 20, 99999u + (uint32_t)(b * 50), +40000 - b * 500, s1);
			for (int k = 0; k < 8; k++) s2[k] = PDS_ZERO_WORD;   // idle slot
		} else {
			pds_encode_cospas2_slot(fgb_long, 1, 1, 0, 1, 18, 43210.5 + b * 0.25, 406028123.5, s0);
			pds_encode_cospas2_slot(fgb_short, 0, 0, 1, 2, 12, 1000.0 + b * 0.25, 406037500.0, s1);
			for (int k = 0; k < 8; k++) s2[k] = PDS_ZERO_WORD;
		}
		for (int k = 0; k < 8; k++) push_word_bits(tx_bits, &nbits, s0[k]);
		for (int k = 0; k < 8; k++) push_word_bits(tx_bits, &nbits, s1[k]);
		for (int k = 0; k < 8; k++) push_word_bits(tx_bits, &nbits, s2[k]);
	}

	double fs = 125000.0;
	double dur_s = (double)nbits / bit_rate_hz;
	size_t nsamp = (size_t)(dur_s * fs);
	// Signal amplitude A = 1 -> total power = 1 -> N0 = 10^(-cn0/10), per-component noise std = sqrt(N0 * fs / 2)
	double n0 = pow(10.0, -cn0_total_dbhz / 10.0);
	double sig_n = sqrt(0.5 * n0 * fs);

	test_obs_t obs = {0};
	leo_demod_cfg_t cfg = {
		.fs = fs,
		.max_doppler_hz = 45000.0,
		.acq_snr_db = 12.0,
		.pll_bw_hz = 35.0,
		.tel_interval_s = 0.5,
		.chase_L = 8,
		.on_msg = on_test_msg,
		.on_tel = on_test_tel,
		.cb_ctx = &obs
	};
	leo_demod_t *d = leo_demod_new(&cfg);

	cf_t *buf = malloc(sizeof(cf_t) * 4096);
	double ph = 0.7;   // arbitrary initial carrier phase
	double dt = 1.0 / fs;
	size_t idx = 0;
	while (idx < nsamp) {
		size_t m = nsamp - idx;
		if (m > 4096) m = 4096;
		for (size_t i = 0; i < m; i++) {
			double t = (double)(idx + i) * dt;
			double f_inst = f_start_hz + f_rate_hz_s * t;
			ph += 2.0 * M_PI * f_inst * dt;
			double bit_f = t * bit_rate_hz;
			int bi = (int)bit_f;
			double frac = bit_f - (double)bi;
			int bit = bi < nbits ? tx_bits[bi] : 0;
			// Biphase-L: 1 -> +1 first half, -1 second half; 0 -> -1 first half, +1 second half
			double sym = bit ? (frac < 0.5 ? +1.0 : -1.0) : (frac < 0.5 ? -1.0 : +1.0);
			if (invert_pol) sym = -sym;
			double tot_ph = ph + mod_idx * sym;
			buf[i] = (float)(cos(tot_ph) + sig_n * rand_n()) +
			         (float)(sin(tot_ph) + sig_n * rand_n()) * I;
		}
		leo_demod_push(d, buf, m);
		idx += m;
	}

	leo_telemetry_t fin;
	leo_demod_get_telemetry(d, &fin);
	double exp_carrier_cn0 = cn0_total_dbhz + 20.0 * log10(cos(mod_idx));
	double exp_ebn0 = cn0_total_dbhz + 20.0 * log10(sin(mod_idx)) - 10.0 * log10(bit_rate_hz);
	printf("  %-34s locked=%d pds=%d blocks=%lld msgs=%d (L=%d S=%d RT=%d PB=%d) "
	       "C/N0=%.1f(exp %.1f) Eb/N0=%.1f(exp %.1f) rate=%.1f(exp %.1f)\n",
	       label, fin.carrier_locked, fin.pds_locked, fin.blocks_ok, obs.n_msgs,
	       obs.n_long, obs.n_short, obs.n_rt, obs.n_pb,
	       fin.cn0_dbhz, exp_carrier_cn0, fin.ebn0_db, exp_ebn0,
	       fin.doppler_rate_hz_s, f_rate_hz_s);

	assert(fin.carrier_locked == 1);
	assert(obs.n_msgs >= expect_min_msgs);
	assert(fabs(fin.cn0_dbhz - exp_carrier_cn0) < 2.0);
	assert(fabs(fin.doppler_rate_hz_s - f_rate_hz_s) < 25.0);
	if (!is_cospas) {
		assert(obs.n_sarp3 == obs.n_msgs);
		// BCH-1 protects bits 24..105 (first 20 hex chars); short bits 106..111 are uncoded
		assert(strncmp(obs.last.hex, hex_short, 20) == 0 || strncmp(obs.last.hex, hex_long, 20) == 0);
	} else {
		assert(obs.n_cospas2 == obs.n_msgs);
		assert(strncmp(obs.last.hex, hex_short, 20) == 0 || strncmp(obs.last.hex, hex_long, 20) == 0);
		assert(fabs(obs.last.f_406_hz - 406037500.0) < 0.05 || fabs(obs.last.f_406_hz - 406028123.5) < 0.05);
	}

	free(buf);
	free(tx_bits);
	leo_demod_free(d);
}

int main(void) {
	fgb_init();
	printf("Running leosar-rx synthetic pass tests...\n");

	// 1. Nominal MetOp-C zenith pass: +15 kHz sweeping at -311 Hz/s, 2399.8 bps, m=0.39 rad, strong C/N0=58 dB-Hz
	run_rf_pass_test("SARP-3 zenith (-311 Hz/s, 58dBHz)", 0, 58.0, +15000.0, -311.0, 2399.8, 0.39, 0, 24, 38);

	// 2. Inverted polarity (e.g. LO/IQ flip) at high Doppler +34 kHz, moderate C/N0=50 dB-Hz (Eb/N0 ~ 7.8 dB)
	run_rf_pass_test("SARP-3 inverted (+34kHz, 50dBHz)", 0, 50.0, +34000.0, -45.0, 2399.8, 0.39, 1, 24, 34);

	// 3. Weak horizon pass: C/N0=46 dB-Hz (Eb/N0 ~ 3.8 dB! Chase-II soft BCH recovery!)
	run_rf_pass_test("SARP-3 weak edge (46dBHz, EbN0 3.8)", 0, 46.0, -28000.0, -25.0, 2399.8, 0.39, 0, 28, 20);

	// 4. Cospas SARP-2 (Meteor-M2) at 2400.0 bps, m=0.40 rad, -120 Hz/s
	run_rf_pass_test("Cospas SARP-2 (-120 Hz/s, 54dBHz)", 1, 54.0, +22000.0, -120.0, 2400.0, 0.40, 0, 20, 30);

	printf("ALL LEOSAR TESTS PASSED!\n");
	return 0;
}
