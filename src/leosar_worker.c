// Copyright (c) 2026 Mike Brown
// SPDX-License-Identifier: GPL-3.0-or-later
#define _GNU_SOURCE
#include "leosar_worker.h"
#include "leo_demod.h"
#include "out.h"
#include "pds.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define LEO_RING_CAP (1u << 21)   // 2,097,152 decimated samples (~16.7 s at 125 kS/s, 16 MB)
#define LEO_RING_MASK (LEO_RING_CAP - 1u)

struct leosar_worker {
	// Producer side (owned exclusively by reader_main / leosar_worker_push)
	chan_stream_t *ch;
	int D1;
	cf_t *dec_buf;
	size_t dec_cap;

	// Decimated sample ring buffer (shared between producer and worker thread)
	cf_t *ring;
	size_t head, tail, count;
	int eof;
	int live;
	pthread_mutex_t mu;
	pthread_cond_t cv_data, cv_space;

	// Worker side (owned exclusively by worker thread)
	pthread_t th;
	leo_demod_t *demod;
	double fs_w;
	double start_ms;
	double start_offset_s;
	char arch_dir[512];
	FILE *arch_fp;
	char arch_day[16];

	// Lock-free telemetry counters
	atomic_llong n_msgs;
	atomic_llong n_blocks;
	atomic_llong n_carrier;
	atomic_llong n_dropped;
};

static double wall_now_ms(void) {
	struct timeval tv;
	gettimeofday(&tv, NULL);
	return (double)tv.tv_sec * 1000.0 + (double)tv.tv_usec / 1000.0;
}

static void fmt_utc_ms(double ms, char out[64]) {
	time_t sec = (time_t)(ms / 1000.0);
	int rem = (int)llround(ms - (double)sec * 1000.0);
	if (rem < 0) { sec--; rem += 1000; }
	if (rem >= 1000) { sec++; rem -= 1000; }
	struct tm tm;
	gmtime_r(&sec, &tm);
	snprintf(out, 64, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
	         tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
	         tm.tm_hour, tm.tm_min, tm.tm_sec, rem);
}

static void leo_archive_write(leosar_worker_t *w, const char *json) {
	char day[16];
	time_t now = time(NULL);
	struct tm tm;
	gmtime_r(&now, &tm);
	strftime(day, sizeof day, "%Y-%m-%d", &tm);
	if (!w->arch_fp || strcmp(day, w->arch_day)) {
		if (w->arch_fp) fclose(w->arch_fp);
		char path[600];
		snprintf(path, sizeof path, "%s/leosar-%s.jsonl", w->arch_dir, day);
		w->arch_fp = fopen(path, "a");
		if (!w->arch_fp) {
			perror(path);
			return;
		}
		snprintf(w->arch_day, sizeof w->arch_day, "%s", day);
	}
	fputs(json, w->arch_fp);
	fputc('\n', w->arch_fp);
	fflush(w->arch_fp);
}

static void on_leo_msg(const pds_msg_t *m, const leo_telemetry_t *tel, void *vctx) {
	leosar_worker_t *w = (leosar_worker_t *)vctx;
	atomic_fetch_add(&w->n_msgs, 1);
	atomic_store(&w->n_blocks, tel->blocks_ok);

	double t_s = w->start_offset_s + tel->sample_time_s;
	double rx_ms = w->live ? wall_now_ms()
	             : (w->start_ms > 0.0 ? w->start_ms + t_s * 1000.0 : 0.0);
	char utc[64] = "";
	if (rx_ms > 0.0) fmt_utc_ms(rx_ms, utc);

	const char *sarp_str = m->kind == SARP_SARSAT_3 ? "SARP-3"
	                     : m->kind == SARP_COSPAS_2 ? "COSPAS-SARP-2" : "UNKNOWN";

	jbuf_t jb = {0};
	jb_raw(&jb, "{");
	jb_key(&jb, "type"); jb_str(&jb, "pds_msg");
	if (utc[0]) { jb_key(&jb, "utc"); jb_str(&jb, utc); }
	jb_key(&jb, "t_s"); jb_printf(&jb, "%.3f", t_s);
	jb_key(&jb, "sarp"); jb_str(&jb, sarp_str);
	jb_key(&jb, "hex"); jb_str(&jb, m->hex);
	jb_key(&jb, "country"); jb_printf(&jb, "%d", m->country);
	jb_key(&jb, "long"); jb_raw(&jb, m->fgb.long_frame ? "true" : "false");
	jb_key(&jb, "orbitography"); jb_raw(&jb, m->orbitography ? "true" : "false");
	jb_key(&jb, "realtime"); jb_raw(&jb, m->realtime ? "true" : "false");
	jb_key(&jb, "latest"); jb_raw(&jb, m->latest ? "true" : "false");
	jb_key(&jb, "f_406_hz"); jb_printf(&jb, "%.3f", m->f_406_hz);
	jb_key(&jb, "dop_raw"); jb_printf(&jb, "%d", (int)m->dop_raw);
	jb_key(&jb, "dop_par_ok"); jb_raw(&jb, m->dop_par_ok ? "true" : "false");
	jb_key(&jb, "time_raw"); jb_printf(&jb, "%u", m->time_raw);
	jb_key(&jb, "time_par_ok"); jb_raw(&jb, m->time_par_ok ? "true" : "false");
	jb_key(&jb, "time_rel_s"); jb_printf(&jb, "%.3f", m->time_rel_s);
	if (m->cospas_utc_s >= 0.0) {
		jb_key(&jb, "cospas_utc_s"); jb_printf(&jb, "%.3f", m->cospas_utc_s);
	}
	jb_key(&jb, "pe_dbm"); jb_printf(&jb, "%.2f", m->pe_dbm);
	if (!isnan(m->sno_dbhz)) {
		jb_key(&jb, "sno_dbhz"); jb_printf(&jb, "%.1f", m->sno_dbhz);
	}
	if (m->dru > 0) { jb_key(&jb, "dru"); jb_printf(&jb, "%d", m->dru); }
	jb_key(&jb, "bch1_flips"); jb_printf(&jb, "%d", m->fgb.bch1_flips);
	jb_key(&jb, "bch2_flips"); jb_printf(&jb, "%d", m->fgb.bch2_flips);
	jb_key(&jb, "pdf2"); jb_printf(&jb, "%d", m->fgb.pdf2);
	jb_key(&jb, "sync_errs"); jb_printf(&jb, "%d", m->sync_errs);
	jb_key(&jb, "msg_sync_errs"); jb_printf(&jb, "%d", m->msg_sync_errs);
	jb_key(&jb, "inverted"); jb_raw(&jb, m->inverted ? "true" : "false");
	jb_key(&jb, "block"); jb_printf(&jb, "%d", m->block_num);
	jb_key(&jb, "slot"); jb_printf(&jb, "%d", m->slot);
	jb_key(&jb, "dl_doppler_hz"); jb_printf(&jb, "%.1f", tel->doppler_hz);
	jb_key(&jb, "dl_cn0_dbhz"); jb_printf(&jb, "%.2f", isnan(tel->cn0_dbhz) ? 0.0 : tel->cn0_dbhz);
	jb_key(&jb, "dl_ebn0_db"); jb_printf(&jb, "%.2f", isnan(tel->ebn0_db) ? 0.0 : tel->ebn0_db);
	jb_key(&jb, "mean_llr"); jb_printf(&jb, "%.2f", m->mean_bit_llr);
	jb_raw(&jb, "}");
	leo_archive_write(w, jb.s);
	jb_free(&jb);
}

static void on_leo_tel(const leo_telemetry_t *tel, void *vctx) {
	leosar_worker_t *w = (leosar_worker_t *)vctx;
	atomic_fetch_add(&w->n_carrier, 1);
	atomic_store(&w->n_blocks, tel->blocks_ok);

	double t_s = w->start_offset_s + tel->sample_time_s;
	double rx_ms = w->live ? wall_now_ms()
	             : (w->start_ms > 0.0 ? w->start_ms + t_s * 1000.0 : 0.0);
	char utc[64] = "";
	if (rx_ms > 0.0) fmt_utc_ms(rx_ms, utc);

	jbuf_t jb = {0};
	jb_raw(&jb, "{");
	jb_key(&jb, "type"); jb_str(&jb, "carrier");
	if (utc[0]) { jb_key(&jb, "utc"); jb_str(&jb, utc); }
	jb_key(&jb, "t_s"); jb_printf(&jb, "%.3f", t_s);
	jb_key(&jb, "locked"); jb_raw(&jb, tel->carrier_locked ? "true" : "false");
	jb_key(&jb, "pds_locked"); jb_raw(&jb, tel->pds_locked ? "true" : "false");
	jb_key(&jb, "doppler_hz"); jb_printf(&jb, "%.2f", tel->doppler_hz);
	jb_key(&jb, "rate_hz_s"); jb_printf(&jb, "%.2f", tel->doppler_rate_hz_s);
	if (!isnan(tel->cn0_dbhz)) { jb_key(&jb, "cn0_dbhz"); jb_printf(&jb, "%.2f", tel->cn0_dbhz); }
	if (!isnan(tel->ebn0_db)) { jb_key(&jb, "ebn0_db"); jb_printf(&jb, "%.2f", tel->ebn0_db); }
	if (!isnan(tel->mod_idx_rad)) { jb_key(&jb, "mod_idx_rad"); jb_printf(&jb, "%.3f", tel->mod_idx_rad); }
	jb_key(&jb, "bit_rate_hz"); jb_printf(&jb, "%.2f", tel->bit_rate_hz);
	jb_key(&jb, "blocks_ok"); jb_printf(&jb, "%lld", tel->blocks_ok);
	jb_key(&jb, "msgs_ok"); jb_printf(&jb, "%lld", tel->msgs_ok);
	jb_key(&jb, "msgs_fail"); jb_printf(&jb, "%lld", tel->msgs_fail);
	jb_key(&jb, "slots_idle"); jb_printf(&jb, "%lld", tel->slots_idle);
	jb_key(&jb, "slots_hk"); jb_printf(&jb, "%lld", tel->slots_hk);
	jb_raw(&jb, "}");
	leo_archive_write(w, jb.s);
	jb_free(&jb);
}

static void *worker_main(void *arg) {
	leosar_worker_t *w = (leosar_worker_t *)arg;
	const size_t BATCH = 8192;
	cf_t *buf = malloc(sizeof(cf_t) * BATCH);

	for (;;) {
		pthread_mutex_lock(&w->mu);
		while (w->count == 0 && !w->eof)
			pthread_cond_wait(&w->cv_data, &w->mu);
		if (w->count == 0 && w->eof) {
			pthread_mutex_unlock(&w->mu);
			break;
		}
		size_t take = w->count < BATCH ? w->count : BATCH;
		size_t first = LEO_RING_CAP - w->tail;
		if (first > take) first = take;
		memcpy(buf, w->ring + w->tail, sizeof(cf_t) * first);
		if (take > first)
			memcpy(buf + first, w->ring, sizeof(cf_t) * (take - first));
		w->tail = (w->tail + take) & LEO_RING_MASK;
		w->count -= take;
		pthread_cond_signal(&w->cv_space);
		pthread_mutex_unlock(&w->mu);

		leo_demod_push(w->demod, buf, take);
	}

	free(buf);
	return NULL;
}

leosar_worker_t *leosar_worker_new(const leosar_worker_cfg_t *cfg) {
	if (!cfg || !cfg->archive_dir || !cfg->archive_dir[0]) {
		fprintf(stderr, "--leosar-archive: directory path required\n");
		return NULL;
	}
	struct stat st;
	if (stat(cfg->archive_dir, &st) || !S_ISDIR(st.st_mode)) {
		fprintf(stderr, "--leosar-archive %s: not a directory\n", cfg->archive_dir);
		return NULL;
	}
	if (access(cfg->archive_dir, W_OK)) {
		fprintf(stderr, "--leosar-archive %s: not writable\n", cfg->archive_dir);
		return NULL;
	}

	double dl_hz = cfg->downlink_hz > 0.0 ? cfg->downlink_hz : 1544.5e6;
	double f_off = dl_hz - cfg->center_hz;
	if (fabs(f_off) + 50000.0 > 0.5 * cfg->fs) {
		fprintf(stderr, "leosar: target %.4f MHz (offset %+.1f kHz) outside %.0f S/s input centered at %.4f MHz\n",
		        dl_hz / 1e6, f_off / 1e3, cfg->fs, cfg->center_hz / 1e6);
		return NULL;
	}

	int D1 = (int)floor(cfg->fs / 120000.0);
	if (D1 < 1) D1 = 1;
	double fs_w = cfg->fs / (double)D1;
	double dc_notch = cfg->dc_notch_hz;
	if (dc_notch < 0.0)
		dc_notch = fabs(f_off) < 1000.0 ? 400.0 : 0.0;

	leosar_worker_t *w = calloc(1, sizeof *w);
	if (!w) return NULL;
	snprintf(w->arch_dir, sizeof w->arch_dir, "%s", cfg->archive_dir);
	w->D1 = D1;
	w->fs_w = fs_w;
	w->live = cfg->live;
	w->start_ms = cfg->start_ms;
	w->start_offset_s = cfg->start_offset_s;

	if (D1 > 1 || fabs(f_off) > 1.0) {
		double bw = fmin(105000.0, 0.84 * fs_w);
		w->ch = chan_stream_new(cfg->fs, f_off, D1, bw);
	}
	w->dec_cap = 8192;
	w->dec_buf = malloc(sizeof(cf_t) * w->dec_cap);
	w->ring = malloc(sizeof(cf_t) * LEO_RING_CAP);

	leo_demod_cfg_t dcfg = {
		.fs = fs_w,
		.max_doppler_hz = 45000.0,
		.dc_notch_hz = dc_notch,
		.acq_snr_db = 12.0,
		.pll_bw_hz = 35.0,
		.tel_interval_s = 1.0,
		.tel_idle_s = 30.0,
		.chase_L = cfg->chase_L > 0 ? cfg->chase_L : 8,
		.on_msg = on_leo_msg,
		.on_tel = on_leo_tel,
		.cb_ctx = w
	};
	w->demod = leo_demod_new(&dcfg);

	pthread_mutex_init(&w->mu, NULL);
	pthread_cond_init(&w->cv_data, NULL);
	pthread_cond_init(&w->cv_space, NULL);

	if (pthread_create(&w->th, NULL, worker_main, w) != 0) {
		perror("pthread_create(leosar)");
		leo_demod_free(w->demod);
		if (w->ch) chan_stream_free(w->ch);
		free(w->dec_buf);
		free(w->ring);
		free(w);
		return NULL;
	}

	fprintf(stderr, "meosar-rx: LEOSAR PDS enabled -> %.4f MHz (off %+.1f kHz, D1=%d -> %.1f kS/s, dc_notch=%.0f Hz, archive=%s)\n",
	        dl_hz / 1e6, f_off / 1e3, D1, fs_w / 1e3, dc_notch, w->arch_dir);
	return w;
}

void leosar_worker_push(leosar_worker_t *w, const cf_t *xin, size_t n) {
	if (!w || n == 0) return;

	const cf_t *src = xin;
	size_t nw = n;
	if (w->ch) {
		size_t need = n / (size_t)w->D1 + 256;
		if (need > w->dec_cap) {
			w->dec_cap = need;
			w->dec_buf = realloc(w->dec_buf, sizeof(cf_t) * w->dec_cap);
		}
		nw = chan_stream_push(w->ch, xin, n, w->dec_buf, w->dec_cap);
		if (nw == 0) return;
		src = w->dec_buf;
	}

	pthread_mutex_lock(&w->mu);
	if (w->live) {
		if (LEO_RING_CAP - w->count < nw) {
			atomic_fetch_add(&w->n_dropped, (long long)nw);
			pthread_mutex_unlock(&w->mu);
			return;
		}
	} else {
		while (LEO_RING_CAP - w->count < nw && !w->eof)
			pthread_cond_wait(&w->cv_space, &w->mu);
		if (w->eof) {
			pthread_mutex_unlock(&w->mu);
			return;
		}
	}
	size_t first = LEO_RING_CAP - w->head;
	if (first > nw) first = nw;
	memcpy(w->ring + w->head, src, sizeof(cf_t) * first);
	if (nw > first)
		memcpy(w->ring, src + first, sizeof(cf_t) * (nw - first));
	w->head = (w->head + nw) & LEO_RING_MASK;
	w->count += nw;
	pthread_cond_signal(&w->cv_data);
	pthread_mutex_unlock(&w->mu);
}

void leosar_worker_stats(const leosar_worker_t *w, long long *msgs_ok, long long *blocks_ok, long long *dropped) {
	if (!w) return;
	if (msgs_ok) *msgs_ok = atomic_load(&w->n_msgs);
	if (blocks_ok) *blocks_ok = atomic_load(&w->n_blocks);
	if (dropped) *dropped = atomic_load(&w->n_dropped);
}

void leosar_worker_finish(leosar_worker_t *w) {
	if (!w) return;
	pthread_mutex_lock(&w->mu);
	w->eof = 1;
	pthread_cond_broadcast(&w->cv_data);
	pthread_cond_broadcast(&w->cv_space);
	pthread_mutex_unlock(&w->mu);

	pthread_join(w->th, NULL);

	leo_telemetry_t fin;
	leo_demod_get_telemetry(w->demod, &fin);
	long long drop = atomic_load(&w->n_dropped);
	fprintf(stderr, "meosar-rx: LEOSAR done: blocks_ok=%lld, msgs_ok=%lld, msgs_fail=%lld, idle=%lld, hk=%lld%s\n",
	        fin.blocks_ok, fin.msgs_ok, fin.msgs_fail, fin.slots_idle, fin.slots_hk,
	        drop ? " (dropped decimated samples)" : "");

	if (w->arch_fp) fclose(w->arch_fp);
	leo_demod_free(w->demod);
	if (w->ch) chan_stream_free(w->ch);
	pthread_cond_destroy(&w->cv_data);
	pthread_cond_destroy(&w->cv_space);
	pthread_mutex_destroy(&w->mu);
	free(w->dec_buf);
	free(w->ring);
	free(w);
}
