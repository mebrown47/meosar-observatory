// SPDX-License-Identifier: GPL-3.0-or-later
// High-dynamics 1544.5 MHz LEOSAR residual-carrier + 2400 bps Biphase-L PDS demodulator.
//
// Signal model (C/S T.003 Table 2.4):
//   s(t) = A * exp(j * (phi(t) + m * b(t))),  m ~= 0.39 rad (Sarsat), 0.28..0.92 rad (Cospas)
//   b(t) in {-1, +1} is 2400 bps Biphase-L (zero mean, spectral null at DC).
//   Re(z) = A * cos(m)  [residual carrier, >85% power]
//   Im(z) = A * sin(m) * b(t)  [quadrature Biphase-L data, orthogonal to carrier]
//
// Architecture:
//   1. Unlocked: 4096-pt Hann FFT acquisition across [-max_doppler, +max_doppler], requiring
//      2 consistent peaks to reject spurs and seed both frequency and frequency rate.
//   2. Locked: 3rd-order (Type-III) residual-carrier PLL with exact 2-bit (1/1200 s) pre-detection
//      integrate-and-dump so Biphase-L modulation integrates to zero and low-SNR atan2 stays linear.
//      Zero steady-state phase error under +/-450 Hz/s zenith LEO Doppler rates.
//   3. Out-of-band noise PSD monitor (14..30 kHz from carrier) gives calibrated C/N0 (dB-Hz) and
//      Eb/N0 (dB) every second, plus flywheel lock supervision.
//   4. Quadrature LPF + decimation to ~25 kS/s -> fractional-sample Biphase-L matched filter with
//      Early-Late 2nd-order PI clock recovery + Manchester half-bit ambiguity guard -> soft LLRs
//      into C/S T.003 PDS deframer + Chase-II FGB BCH decoder.
#include "leo_demod.h"

#include <fftw3.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define ACQ_NFFT 4096
#define NOISE_NFFT 512
#define BB_BUF_CAP 2048

struct leo_demod {
	leo_demod_cfg_t cfg;
	double fs;
	long long n_samples;

	// Acquisition FFT
	fftwf_complex *acq_in, *acq_out;
	fftwf_plan acq_plan;
	float acq_win[ACQ_NFFT];
	cf_t acq_buf[ACQ_NFFT];
	int acq_fill;
	int acq_prev_valid;
	double acq_prev_f;
	double acq_prev_cn0;

	// Out-of-band noise PSD FFT (on derotated samples)
	fftwf_complex *n_in, *n_out;
	fftwf_plan n_plan;
	float n_win[NOISE_NFFT];
	cf_t n_buf[NOISE_NFFT];
	int n_fill;
	double noise_psd_smooth;   // N0 in linear power/Hz
	int noise_psd_valid;

	// Type-III residual-carrier PLL
	int locked;
	double phase;              // rad
	double omega;              // rad/s (2*pi*f_doppler)
	double alpha;              // rad/s^2 (2*pi*f_rate)
	double lock_age_s;         // seconds since acquiring lock
	double lock_start_f;       // Hz at acquisition (detects stationary spurs)
	double unlock_timer_s;     // leaky-integrator low-SNR timer while locked

	// Temporary blacklist for stationary non-PDS spurs / GEOSAR carriers
	double bl_f[16];
	double bl_until[16];
	int bl_next;
	double last_bg_scan_s;

	// Exact 2-bit (~0.833 ms) pre-detection accumulator for PLL discriminator
	int n_upd;                 // round(fs / 1200.0)
	double t_upd;              // n_upd / fs
	int upd_cnt;
	double sum_i, sum_q;

	// Carrier amplitude / power / SNR smoothing
	double amp_i_smooth;       // smoothed residual carrier amplitude A*cos(m)
	double q_rms_smooth;       // smoothed quadrature RMS
	double cn0_dbhz;
	double ebn0_db;
	double mod_idx_rad;

	// Stage-2 baseband LPF + decimation of derotated Q (and I) to fs_bb (~25 kS/s)
	int d2;
	double fs_bb;
	int lpf_ntaps;
	float *lpf_h;
	float *lpf_q_hist;
	int lpf_pos;
	int d2_cnt;

	// Biphase-L matched filter & Early-Late 2nd-order PI clock recovery at fs_bb
	float bb_buf[BB_BUF_CAP];
	int bb_len;
	double bit_pos;            // start of next bit in bb_buf (fractional samples)
	double sps;                // samples per bit (nominal fs_bb / 2400.0)
	double sps_nom, sps_min, sps_max;

	// Manchester half-bit ambiguity guard
	double sum_p2, sum_m2;
	int half_cnt;

	// Soft LLR amplitude/noise estimator
	double bit_mu;
	double bit_var;
	int bit_stat_init;

	// PDS deframer
	pds_deframer_t pds;

	// Telemetry pacing
	double last_tel_s;
};

static int cmp_float(const void *a, const void *b) {
	float x = *(const float *)a, y = *(const float *)b;
	return (x > y) - (x < y);
}

static float median_of(float *arr, int n) {
	if (n <= 0) return 1e-12f;
	qsort(arr, (size_t)n, sizeof(float), cmp_float);
	return arr[n / 2];
}

static void fill_telemetry(const leo_demod_t *d, leo_telemetry_t *t) {
	t->sample_time_s = (double)d->n_samples / d->fs;
	t->carrier_locked = d->locked;
	t->pds_locked = d->pds.locked;
	t->doppler_hz = d->locked ? (d->omega / (2.0 * M_PI)) : d->acq_prev_f;
	t->doppler_rate_hz_s = d->locked ? (d->alpha / (2.0 * M_PI)) : 0.0;
	t->cn0_dbhz = d->cn0_dbhz;
	t->ebn0_db = d->ebn0_db;
	t->mod_idx_rad = d->mod_idx_rad;
	t->bit_rate_hz = d->fs_bb / d->sps;
	t->blocks_ok = d->pds.blocks_ok;
	t->msgs_ok = d->pds.slots_msg_ok;
	t->msgs_fail = d->pds.slots_msg_fail;
	t->slots_idle = d->pds.slots_idle;
	t->slots_hk = d->pds.slots_hk;
}

static void on_pds_msg(const pds_msg_t *msg, void *ctx) {
	leo_demod_t *d = (leo_demod_t *)ctx;
	if (!d->cfg.on_msg) return;
	leo_telemetry_t tel;
	fill_telemetry(d, &tel);
	d->cfg.on_msg(msg, &tel, d->cfg.cb_ctx);
}

leo_demod_t *leo_demod_new(const leo_demod_cfg_t *cfg) {
	leo_demod_t *d = calloc(1, sizeof *d);
	d->cfg = *cfg;
	if (d->cfg.max_doppler_hz <= 0) d->cfg.max_doppler_hz = 45000.0;
	if (d->cfg.acq_snr_db <= 0) d->cfg.acq_snr_db = 12.0;
	if (d->cfg.pll_bw_hz <= 0) d->cfg.pll_bw_hz = 35.0;
	if (d->cfg.tel_interval_s <= 0) d->cfg.tel_interval_s = 1.0;
	if (d->cfg.tel_idle_s <= 0) d->cfg.tel_idle_s = 5.0;
	if (d->cfg.chase_L <= 0) d->cfg.chase_L = 8;

	d->fs = cfg->fs;
	d->n_upd = (int)llround(d->fs / 1200.0);
	if (d->n_upd < 8) d->n_upd = 8;
	d->t_upd = (double)d->n_upd / d->fs;

	// Hann windows (normalized so sum(w^2) = 1 for power PSD scaling)
	double w2_acq = 0.0;
	for (int i = 0; i < ACQ_NFFT; i++) {
		double w = 0.5 - 0.5 * cos(2.0 * M_PI * i / ACQ_NFFT);
		d->acq_win[i] = (float)w;
		w2_acq += w * w;
	}
	float s_acq = (float)(1.0 / sqrt(w2_acq));
	for (int i = 0; i < ACQ_NFFT; i++) d->acq_win[i] *= s_acq;

	double w2_n = 0.0;
	for (int i = 0; i < NOISE_NFFT; i++) {
		double w = 0.5 - 0.5 * cos(2.0 * M_PI * i / NOISE_NFFT);
		d->n_win[i] = (float)w;
		w2_n += w * w;
	}
	float s_n = (float)(1.0 / sqrt(w2_n));
	for (int i = 0; i < NOISE_NFFT; i++) d->n_win[i] *= s_n;

	fftw_plan_lock();
	d->acq_in = fftwf_alloc_complex(ACQ_NFFT);
	d->acq_out = fftwf_alloc_complex(ACQ_NFFT);
	d->acq_plan = fftwf_plan_dft_1d(ACQ_NFFT, d->acq_in, d->acq_out, FFTW_FORWARD, FFTW_ESTIMATE);
	d->n_in = fftwf_alloc_complex(NOISE_NFFT);
	d->n_out = fftwf_alloc_complex(NOISE_NFFT);
	d->n_plan = fftwf_plan_dft_1d(NOISE_NFFT, d->n_in, d->n_out, FFTW_FORWARD, FFTW_ESTIMATE);
	fftw_plan_unlock();

	// Stage-2 baseband decimation to ~25 kS/s (>= 10 samples/bit at 2400 bps)
	d->d2 = (int)floor(d->fs / 24000.0);
	if (d->d2 < 1) d->d2 = 1;
	d->fs_bb = d->fs / (double)d->d2;
	d->lpf_ntaps = 8 * d->d2 + 1;
	if (d->lpf_ntaps < 17) d->lpf_ntaps = 17;
	double cutoff = fmin(9600.0, 0.42 * d->fs_bb);
	d->lpf_h = fir_lowpass(d->lpf_ntaps, cutoff, d->fs, 7.0);
	d->lpf_q_hist = calloc((size_t)d->lpf_ntaps, sizeof(float));

	d->sps_nom = d->fs_bb / 2400.0;
	d->sps = d->sps_nom;
	d->sps_min = d->sps_nom * 0.985;   // tracks up to ~2436 bps
	d->sps_max = d->sps_nom * 1.015;   // tracks down to ~2364 bps
	d->bit_pos = 2.0 * d->sps_nom;

	d->cn0_dbhz = NAN;
	d->ebn0_db = NAN;
	d->mod_idx_rad = NAN;

	pds_init(&d->pds, d->cfg.chase_L, on_pds_msg, d);
	return d;
}

static void reset_tracking(leo_demod_t *d) {
	d->locked = 0;
	d->lock_age_s = 0.0;
	d->unlock_timer_s = 0.0;
	d->upd_cnt = 0;
	d->sum_i = 0.0;
	d->sum_q = 0.0;
	d->amp_i_smooth = 0.0;
	d->q_rms_smooth = 0.0;
	d->bb_len = 0;
	d->bit_pos = 2.0 * d->sps_nom;
	d->sps = d->sps_nom;
	d->sum_p2 = 0.0;
	d->sum_m2 = 0.0;
	d->half_cnt = 0;
	d->bit_stat_init = 0;
	d->acq_fill = 0;
	d->acq_prev_valid = 0;
	pds_reset(&d->pds);
}

// Fractional-sample linear interpolation at index t in bb_buf
static inline float interp_bb(const float *buf, int len, double t) {
	if (t < 0.0) return buf[0];
	int i = (int)t;
	if (i >= len - 1) return buf[len - 1];
	float frac = (float)(t - (double)i);
	return buf[i] + frac * (buf[i + 1] - buf[i]);
}

// Biphase-L matched filter: integral over [t0, t0+sps/2) minus [t0+sps/2, t0+sps), normalized.
// Bit "1" = +phase first half, -phase second half -> positive output!
static double biphase_mf(const float *buf, int len, double t0, double sps) {
	// 8-point midpoint quadrature per half-bit (exact for bandlimited ~10.4 sps signal)
	const int M = 8;
	double half = 0.5 * sps;
	double step = half / (double)M;
	double s1 = 0.0, s2 = 0.0;
	for (int k = 0; k < M; k++) {
		double off = ((double)k + 0.5) * step;
		s1 += interp_bb(buf, len, t0 + off);
		s2 += interp_bb(buf, len, t0 + half + off);
	}
	return (s1 - s2) / (2.0 * (double)M);
}

static void process_bb_sample(leo_demod_t *d, float q_norm) {
	if (d->bb_len >= BB_BUF_CAP) {
		int drop = BB_BUF_CAP / 2;
		memmove(d->bb_buf, d->bb_buf + drop, sizeof(float) * (size_t)(d->bb_len - drop));
		d->bb_len -= drop;
		d->bit_pos -= drop;
		if (d->bit_pos < 2.0 * d->sps) d->bit_pos = 2.0 * d->sps;
	}
	d->bb_buf[d->bb_len++] = q_norm;

	// Wait until we have enough lookahead for prompt, late (+0.25), and half-bit (+0.5)
	while (d->bit_pos + 1.6 * d->sps + 2.0 < (double)d->bb_len) {
		double P = biphase_mf(d->bb_buf, d->bb_len, d->bit_pos, d->sps);
		double E = biphase_mf(d->bb_buf, d->bb_len, d->bit_pos - 0.25 * d->sps, d->sps);
		double L = biphase_mf(d->bb_buf, d->bb_len, d->bit_pos + 0.25 * d->sps, d->sps);
		double M = biphase_mf(d->bb_buf, d->bb_len, d->bit_pos + 0.50 * d->sps, d->sps);

		// Track signal amplitude & variance for calibrated LLRs and Eb/N0
		double ap = fabs(P);
		if (!d->bit_stat_init) {
			d->bit_mu = ap;
			d->bit_var = ap * ap * 0.25 + 1e-6;
			d->bit_stat_init = 1;
		} else {
			d->bit_mu = 0.98 * d->bit_mu + 0.02 * ap;
			double diff = ap - d->bit_mu;
			d->bit_var = 0.98 * d->bit_var + 0.02 * diff * diff;
		}

		// Soft LLR = 2 * P * mu / sigma^2 (capped to keep Chase-II well-conditioned)
		double sigma2 = fmax(d->bit_var, 1e-6);
		double llr = 2.0 * P * d->bit_mu / sigma2;
		if (llr > 15.0) llr = 15.0;
		if (llr < -15.0) llr = -15.0;
		pds_push_bit(&d->pds, llr);

		// Early-Late data-aided timing error detector
		double denom = ap + 0.25 * d->bit_mu + 1e-6;
		double err = (P >= 0.0 ? 1.0 : -1.0) * (L - E) / denom;
		if (err > 1.0) err = 1.0;
		if (err < -1.0) err = -1.0;

		// 2nd-order PI clock recovery
		d->sps += 1.5e-4 * err;
		if (d->sps < d->sps_min) d->sps = d->sps_min;
		if (d->sps > d->sps_max) d->sps = d->sps_max;
		d->bit_pos += d->sps + 0.035 * err * d->sps;

		// Manchester half-bit ambiguity guard: true bit centers have 2x energy of boundaries
		d->sum_p2 += P * P;
		d->sum_m2 += M * M;
		d->half_cnt++;
		if (d->half_cnt >= 64) {
			if (d->sum_m2 > 1.18 * d->sum_p2) {
				d->bit_pos += 0.5 * d->sps;
				// If we weren't PDS-locked yet, clear candidate search
				if (!d->pds.locked) pds_reset(&d->pds);
			}
			d->sum_p2 = 0.0;
			d->sum_m2 = 0.0;
			d->half_cnt = 0;
		}
	}

	// Compact bb_buf once bit_pos gets far from 0
	if (d->bit_pos > 512.0) {
		int drop = (int)(d->bit_pos - 64.0);
		if (drop > 0 && drop < d->bb_len) {
			memmove(d->bb_buf, d->bb_buf + drop, sizeof(float) * (size_t)(d->bb_len - drop));
			d->bb_len -= drop;
			d->bit_pos -= drop;
		}
	}
}

static void update_noise_psd(leo_demod_t *d) {
	for (int i = 0; i < NOISE_NFFT; i++) {
		d->n_in[i] = d->n_buf[i] * d->n_win[i];
	}
	fftwf_execute(d->n_plan);

	// Measure median noise bin power in [14 kHz, 32 kHz] (both + and - sides),
	// well clear of 2400 bps PDS (<10 kHz) and SARR-1/Cospas subcarriers (>=75 kHz).
	float bins[NOISE_NFFT];
	int nb = 0;
	double df = d->fs / (double)NOISE_NFFT;
	double f_lo = fmin(14000.0, 0.25 * d->fs);
	double f_hi = fmin(32000.0, 0.42 * d->fs);
	for (int k = 0; k < NOISE_NFFT; k++) {
		int sk = k < NOISE_NFFT / 2 ? k : k - NOISE_NFFT;
		double f = fabs((double)sk * df);
		if (f >= f_lo && f <= f_hi) {
			float re = crealf(d->n_out[k]), im = cimagf(d->n_out[k]);
			bins[nb++] = re * re + im * im;
		}
	}
	if (nb < 8) return;
	// Window was normalized to sum(w^2)=1, so E[|X[k]|^2] = N0 * fs for complex AWGN of PSD N0!
	// Exponential median = ln(2) * mean -> N0 = median / (ln(2) * fs).
	double med = (double)median_of(bins, nb);
	double n0 = med / (0.6931471805599453 * d->fs);
	if (!d->noise_psd_valid) {
		d->noise_psd_smooth = n0;
		d->noise_psd_valid = 1;
	} else {
		d->noise_psd_smooth = 0.90 * d->noise_psd_smooth + 0.10 * n0;
	}
}

static int is_blacklisted(const leo_demod_t *d, double f_hz, double now_s) {
	for (int i = 0; i < 16; i++) {
		if (d->bl_until[i] > now_s && fabs(f_hz - d->bl_f[i]) < 500.0) return 1;
	}
	return 0;
}

static void add_blacklist(leo_demod_t *d, double f_hz, double now_s, double dur_s) {
	int idx = d->bl_next++ & 15;
	d->bl_f[idx] = f_hz;
	d->bl_until[idx] = now_s + dur_s;
}

static void run_acquisition(leo_demod_t *d, int bg_only) {
	for (int i = 0; i < ACQ_NFFT; i++) {
		d->acq_in[i] = d->acq_buf[i] * d->acq_win[i];
	}
	fftwf_execute(d->acq_plan);

	double now_s = (double)d->n_samples / d->fs;
	double cur_f = d->omega / (2.0 * M_PI);
	double df = d->fs / (double)ACQ_NFFT;
	double f_max = fmin(d->cfg.max_doppler_hz, 0.44 * d->fs);
	float pwr[ACQ_NFFT];
	int nb = 0;
	int best_k = -1;
	float best_p = -1.0f;
	for (int k = 0; k < ACQ_NFFT; k++) {
		int sk = k < ACQ_NFFT / 2 ? k : k - ACQ_NFFT;
		double f = (double)sk * df;
		if (fabs(f) > f_max) continue;
		if (d->cfg.dc_notch_hz > 0.0 && fabs(f) < d->cfg.dc_notch_hz) continue;
		float re = crealf(d->acq_out[k]), im = cimagf(d->acq_out[k]);
		float p = re * re + im * im;
		pwr[nb++] = p;
		if (is_blacklisted(d, f, now_s)) continue;
		if (bg_only && fabs(f - cur_f) < 600.0) continue;
		if (p > best_p) { best_p = p; best_k = k; }
	}
	if (nb < 16 || best_k < 0) return;

	float med = median_of(pwr, nb);
	double mean_n = (double)med / 0.6931471805599453;
	double snr_lin = (double)best_p / fmax(mean_n, 1e-20);
	double snr_db = 10.0 * log10(fmax(snr_lin, 1e-12));

	// Parabolic log-power interpolation for sub-bin frequency accuracy
	int km = (best_k + ACQ_NFFT - 1) & (ACQ_NFFT - 1);
	int kp = (best_k + 1) & (ACQ_NFFT - 1);
	float rm = crealf(d->acq_out[km]), imm = cimagf(d->acq_out[km]);
	float rp = crealf(d->acq_out[kp]), imp = cimagf(d->acq_out[kp]);
	double pm = log(fmax((double)(rm * rm + imm * imm), 1e-20));
	double p0 = log(fmax((double)best_p, 1e-20));
	double pp = log(fmax((double)(rp * rp + imp * imp), 1e-20));
	double denom = pm - 2.0 * p0 + pp;
	double delta = fabs(denom) > 1e-9 ? 0.5 * (pm - pp) / denom : 0.0;
	if (delta > 0.5) delta = 0.5;
	if (delta < -0.5) delta = -0.5;

	int sk = best_k < ACQ_NFFT / 2 ? best_k : best_k - ACQ_NFFT;
	double f_est = ((double)sk + delta) * df;

	// Hann window coherent gain vs noise: ENBW = 1.5 * df, so C/N0 = snr_lin * 1.5 * df
	double cn0 = 10.0 * log10(fmax(snr_lin * 1.5 * df, 1e-6));

	if (bg_only) {
		// While locked without PDS, hand off if a much stronger unblacklisted carrier appears elsewhere
		if (snr_db >= d->cfg.acq_snr_db + 2.0 && cn0 > d->cn0_dbhz + 5.0) {
			reset_tracking(d);
			d->acq_prev_valid = 1;
			d->acq_prev_f = f_est;
			d->acq_prev_cn0 = cn0;
		}
		return;
	}

	d->cn0_dbhz = cn0;
	d->ebn0_db = NAN;
	d->mod_idx_rad = NAN;

	if (snr_db >= d->cfg.acq_snr_db) {
		double dt_acq = (double)ACQ_NFFT / d->fs;
		if (d->acq_prev_valid && fabs(f_est - d->acq_prev_f) <= 200.0) {
			// Confirmed carrier! Seed Type-III PLL with frequency and initial Doppler rate.
			double rate_est = (f_est - d->acq_prev_f) / dt_acq;
			if (rate_est > 400.0) rate_est = 400.0;
			if (rate_est < -400.0) rate_est = -400.0;
			d->locked = 1;
			d->phase = 0.0;
			d->lock_start_f = f_est;
			d->omega = 2.0 * M_PI * (f_est + 0.5 * rate_est * dt_acq);
			d->alpha = 2.0 * M_PI * rate_est;
			d->lock_age_s = 0.0;
			d->unlock_timer_s = 0.0;
			d->upd_cnt = 0;
			d->sum_i = 0.0;
			d->sum_q = 0.0;
			d->amp_i_smooth = 0.0;
			d->q_rms_smooth = 0.0;
			d->noise_psd_valid = 0;
			d->n_fill = 0;
			d->bb_len = 0;
			d->bit_pos = 2.0 * d->sps_nom;
			d->sps = d->sps_nom;
			d->bit_stat_init = 0;
			d->acq_prev_valid = 0;
			d->last_bg_scan_s = now_s;
			pds_reset(&d->pds);
			return;
		}
		d->acq_prev_valid = 1;
		d->acq_prev_f = f_est;
		d->acq_prev_cn0 = cn0;
	} else {
		d->acq_prev_valid = 0;
		d->acq_prev_f = 0.0;
	}
}

void leo_demod_push(leo_demod_t *d, const cf_t *x, size_t n) {
	double dt = 1.0 / d->fs;
	double max_omega = 2.0 * M_PI * (d->cfg.max_doppler_hz + 5000.0);
	double max_alpha = 2.0 * M_PI * 450.0;

	for (size_t i = 0; i < n; i++) {
		d->n_samples++;

		if (!d->locked) {
			d->acq_buf[d->acq_fill++] = x[i];
			if (d->acq_fill == ACQ_NFFT) {
				run_acquisition(d, 0);
				d->acq_fill = 0;
			}
		} else {
			// Periodically scan in background when locked without PDS framing
			if (!d->pds.locked) {
				double now_s = (double)d->n_samples / d->fs;
				if (now_s - d->last_bg_scan_s >= 1.0) {
					d->acq_buf[d->acq_fill++] = x[i];
					if (d->acq_fill == ACQ_NFFT) {
						d->last_bg_scan_s = now_s;
						d->acq_fill = 0;
						run_acquisition(d, 1);
						if (!d->locked) continue;
					}
				}
			}
			// Derotate by NCO
			double c = cos(d->phase), s = sin(d->phase);
			float xr = crealf(x[i]), xi = cimagf(x[i]);
			float zr = (float)(xr * c + xi * s);
			float zi = (float)(xi * c - xr * s);

			// Advance NCO smoothly at sample rate
			d->phase += d->omega * dt + 0.5 * d->alpha * dt * dt;
			d->omega += d->alpha * dt;
			if (d->phase > M_PI) d->phase -= 2.0 * M_PI;
			else if (d->phase < -M_PI) d->phase += 2.0 * M_PI;

			// Feed noise PSD monitor
			d->n_buf[d->n_fill++] = zr + zi * I;
			if (d->n_fill == NOISE_NFFT) {
				update_noise_psd(d);
				d->n_fill = 0;
			}

			// Accumulate exact 2-bit pre-detection window for Type-III PLL
			d->sum_i += (double)zr;
			d->sum_q += (double)zi;
			d->upd_cnt++;
			if (d->upd_cnt == d->n_upd) {
				double mi = d->sum_i / (double)d->n_upd;
				double mq = d->sum_q / (double)d->n_upd;
				double err = atan2(mq, mi);

				// Two-stage Type-III Butterworth PLL (Kaplan Table 5.6: BL = 0.7845 * w0)
				double bl = (d->lock_age_s < 0.35) ? fmax(80.0, d->cfg.pll_bw_hz * 2.0) : d->cfg.pll_bw_hz;
				double w0 = bl / 0.7845;
				double T = d->t_upd;
				d->alpha += (w0 * w0 * w0 * T) * err;
				if (d->alpha > max_alpha) d->alpha = max_alpha;
				if (d->alpha < -max_alpha) d->alpha = -max_alpha;
				d->omega += (1.1 * w0 * w0 * T) * err;
				if (d->omega > max_omega) d->omega = max_omega;
				if (d->omega < -max_omega) d->omega = -max_omega;
				d->phase += (2.4 * w0 * T) * err;

				// Smooth carrier amplitude & compute C/N0
				if (d->amp_i_smooth <= 0.0) d->amp_i_smooth = fmax(mi, 1e-6);
				else d->amp_i_smooth = 0.96 * d->amp_i_smooth + 0.04 * mi;

				d->lock_age_s += T;
				if (d->noise_psd_valid && d->noise_psd_smooth > 0.0) {
					double pc = d->amp_i_smooth > 0.0 ? d->amp_i_smooth * d->amp_i_smooth : 0.0;
					d->cn0_dbhz = 10.0 * log10(fmax(pc / d->noise_psd_smooth, 1e-6));
					if (d->bit_stat_init && d->bit_mu > 0.0) {
						// Signal bit energy Eb = (bit_mu * amp_i)^2 / R_b, where bit_mu is normalized by amp_i!
						// Even cleaner: P is normalized by amp_i -> signal/carrier ratio = bit_mu = tan(m)!!
						double tan_m = d->bit_mu;
						d->mod_idx_rad = atan(tan_m);
						double eb = (tan_m * d->amp_i_smooth) * (tan_m * d->amp_i_smooth) / 2400.0;
						d->ebn0_db = 10.0 * log10(fmax(eb / d->noise_psd_smooth, 1e-6));
					}
					// Leaky-integrator lock supervisor (prevents camping on noisy fluctuations)
					if (d->cn0_dbhz < 23.0 || d->amp_i_smooth <= 0.0) {
						d->unlock_timer_s += T;
					} else {
						d->unlock_timer_s = fmax(0.0, d->unlock_timer_s - 0.5 * T);
					}
					if (d->unlock_timer_s >= 1.2) {
						reset_tracking(d);
					} else if (!d->pds.locked && d->lock_age_s >= 4.0) {
						double f_cur = d->omega / (2.0 * M_PI);
						// Stationary tone with no 0x42BB1F PDS after 4s -> blacklist spur/GEOSAR for 120s
						if (fabs(f_cur - d->lock_start_f) < 60.0) {
							add_blacklist(d, f_cur, (double)d->n_samples / d->fs, 120.0);
							reset_tracking(d);
						}
					}
				}
				d->sum_i = 0.0;
				d->sum_q = 0.0;
				d->upd_cnt = 0;
			}

			// Feed quadrature channel into Stage-2 LPF + decimator
			if (d->locked) {
				d->lpf_q_hist[d->lpf_pos] = zi;
				d->lpf_pos++;
				if (d->lpf_pos == d->lpf_ntaps) d->lpf_pos = 0;
				d->d2_cnt++;
				if (d->d2_cnt == d->d2) {
					d->d2_cnt = 0;
					float acc = 0.0f;
					int p = d->lpf_pos;
					for (int k = 0; k < d->lpf_ntaps; k++) {
						p--;
						if (p < 0) p = d->lpf_ntaps - 1;
						acc += d->lpf_h[k] * d->lpf_q_hist[p];
					}
					double scale = d->amp_i_smooth > 1e-6 ? (1.0 / d->amp_i_smooth) : 1.0;
					process_bb_sample(d, (float)(acc * scale));
				}
			}
		}

		// Periodic telemetry callback
		if (d->cfg.on_tel) {
			double now_s = (double)d->n_samples / d->fs;
			double period = d->locked ? d->cfg.tel_interval_s : d->cfg.tel_idle_s;
			if (now_s - d->last_tel_s >= period) {
				d->last_tel_s = now_s;
				leo_telemetry_t tel;
				fill_telemetry(d, &tel);
				d->cfg.on_tel(&tel, d->cfg.cb_ctx);
			}
		}
	}
}

void leo_demod_get_telemetry(const leo_demod_t *d, leo_telemetry_t *out) {
	fill_telemetry(d, out);
}

void leo_demod_free(leo_demod_t *d) {
	if (!d) return;
	fftw_plan_lock();
	fftwf_destroy_plan(d->acq_plan);
	fftwf_destroy_plan(d->n_plan);
	fftwf_free(d->acq_in);
	fftwf_free(d->acq_out);
	fftwf_free(d->n_in);
	fftwf_free(d->n_out);
	fftw_plan_unlock();
	free(d->lpf_h);
	free(d->lpf_q_hist);
	free(d);
}
