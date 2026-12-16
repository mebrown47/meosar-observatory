// SPDX-License-Identifier: GPL-3.0-or-later
// meosar-rx: Cospas-Sarsat 406 MHz beacon bursts relayed on the MEOSAR L-band downlink
// (Galileo SAR 1544.05-1544.15 MHz, GLONASS-K 1544.85-1544.95 MHz).
//
// The input is channelised as it streams into one 125 kS/s stream per SAR band. Every 8 s
// block of a band stream (plus 0.3 s before and 0.9 s after) goes through the FGB chain:
// coherent CW detector -> coherent demodulator -> Chase-II BCH -> relay combining. One JSON
// record per candidate on stdout (and UDP), same fields as the Python prototype.
#include <getopt.h>
#include <pthread.h>
#include <math.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "detect.h"
#include "dsp.h"
#include "fgb.h"
#include "fgb_demod.h"
#include "fgb_repeat.h"
#include "input.h"
#include "leosar_worker.h"
#include "out.h"
#include "sgb_rx.h"
#include "version.h"

#define D1 20
#define PRE 0.3
#define POST 1.3   // a whole SGB burst (1.0 s) must fit after the block end

typedef struct {
	const char *name;
	double lo, hi, mid;
	chan_stream_t *cs;
	cf_t *buf;            // band samples with absolute indices [base, base+len)
	long long base;
	size_t len, cap;
} band_t;

static volatile sig_atomic_t stop;
static void on_sig(int s) { (void)s; stop = 1; }

// ---- worker pool: FGB detection (per band) and demodulation (per candidate) in parallel ----
// Persistent threads, so each keeps its FFT plans (per thread) from block to block. pool_run()
// hands out jobs 0..n-1 to the workers and the calling thread, and returns when all are done.
typedef struct {
	pthread_t th[16];
	int nth, quit, gen, busy, njobs;
	atomic_int next;
	void (*fn)(void *ctx, int job);
	void *ctx;
	pthread_mutex_t mu;
	pthread_cond_t go, done;
} pool_t;

static void pool_jobs(pool_t *p) {
	for (int j; (j = atomic_fetch_add(&p->next, 1)) < p->njobs;) p->fn(p->ctx, j);
}

static void *pool_main(void *arg) {
	pool_t *p = arg;
	int seen = 0;
	pthread_mutex_lock(&p->mu);
	for (;;) {
		while (!p->quit && p->gen == seen) pthread_cond_wait(&p->go, &p->mu);
		if (p->quit) break;
		seen = p->gen;
		pthread_mutex_unlock(&p->mu);
		pool_jobs(p);
		pthread_mutex_lock(&p->mu);
		if (--p->busy == 0) pthread_cond_signal(&p->done);
	}
	pthread_mutex_unlock(&p->mu);
	return NULL;
}

// nthreads: all of them, the caller included (1 = no extra threads).
static void pool_init(pool_t *p, int nthreads) {
	memset(p, 0, sizeof *p);
	pthread_mutex_init(&p->mu, NULL);
	pthread_cond_init(&p->go, NULL);
	pthread_cond_init(&p->done, NULL);
	for (int i = 0; i < nthreads - 1 && i < 16; i++)
		if (!pthread_create(&p->th[p->nth], NULL, pool_main, p)) p->nth++;
}

static void pool_run(pool_t *p, void (*fn)(void *, int), void *ctx, int njobs) {
	if (njobs <= 0) return;
	pthread_mutex_lock(&p->mu);
	p->fn = fn; p->ctx = ctx; p->njobs = njobs;
	atomic_store(&p->next, 0);
	p->busy = p->nth;
	p->gen++;
	pthread_cond_broadcast(&p->go);
	pthread_mutex_unlock(&p->mu);
	pool_jobs(p);
	pthread_mutex_lock(&p->mu);
	while (p->busy > 0) pthread_cond_wait(&p->done, &p->mu);
	pthread_mutex_unlock(&p->mu);
}

static void pool_free(pool_t *p) {
	pthread_mutex_lock(&p->mu);
	p->quit = 1;
	pthread_cond_broadcast(&p->go);
	pthread_mutex_unlock(&p->mu);
	for (int i = 0; i < p->nth; i++) pthread_join(p->th[i], NULL);
}

// One block's FGB work, shared by the jobs.
typedef struct {
	band_t *bands;
	cf_t **loc;
	size_t *len;
	double *t_y0;
	double thr, f1;
	int L;
	cand_t *cands[3];
	int nc[3];
	int *jb, *jc;          // candidate job -> band, candidate
	fgb_rec_t *jrec;       // candidate job -> its record
	char *jok;
} fgb_work_t;

static void detect_job(void *ctx, int bi) {
	fgb_work_t *w = ctx;
	band_t *b = &w->bands[bi];
	w->nc[bi] = fgb_detect(w->loc[bi], w->len[bi], w->f1, b->mid, b->lo, b->hi, w->t_y0[bi], w->thr, w->cands[bi], 4096);
}

static void demod_job(void *ctx, int j) {
	fgb_work_t *w = ctx;
	int bi = w->jb[j];
	const cand_t *c = &w->cands[bi][w->jc[j]];
	w->jok[j] = (char)fgb_process_candidate(w->loc[bi], w->len[bi], w->f1, w->bands[bi].mid, w->t_y0[bi], c->t, c->f, w->L, &w->jrec[j]);
}

static void usage(void) {
	fprintf(stderr,
	        "meosar-rx " MEOSAR_VERSION "\n"
	        "usage: meosar-rx -i INPUT [options]\n"
	        "  -i INPUT         recording (.sigmf-meta/.sigmf-data or raw with -F), or airspy[:SERIAL],\n"
	        "                   hackrf[:SERIAL], rtl_tcp:HOST:PORT, spyserver:HOST:PORT\n"
	        "  -F FMT           raw file format: cu8, cs8, cs16, cf32\n"
	        "  -c HZ            centre frequency (live input; default 1544.5e6)\n"
	        "  -s RATE          sample rate (live input; default 2.5e6, rtl_tcp 2.56e6)\n"
	        "  -g GAIN -b       gain, bias-tee (antenna power) for live input\n"
	        "  --start S --dur S  part of a recording to process\n"
	        "  --bands LIST     galileo,glonass (default), quiet = noise-only test band\n"
	        "  --thr DB         detector threshold (13)    --L N  Chase order (10, 0 = hard)\n"
	        "  --no-combine     no relay combining         --no-llr  leave soft bits out of records\n"
	        "  --no-repeat      no repeat combining        --repeat-window S  how long weak bursts wait (1200)\n"
	        "  --no-sgb         FGB only                   --sgb-threads N (4)  --sgb-span HZ (8000)\n"
	        "  --fgb-threads N  FGB detection and demodulation threads (one per CPU, up to 4)\n"
	        "  --sgb-thr Z (20) acquisition threshold      --sgb-prez Z (7) preamble threshold\n"
	        "  -u HOST:PORT     UDP output (repeatable)    -q  nothing on stdout\n"
	        "  --archive DIR    also append records to DIR/meosar-YYYY-MM-DD.jsonl (UTC day)\n"
	        "  --leosar-archive DIR  also run concurrent 1544.5 MHz LEOSAR PDS decoder, writing\n"
	        "                   DIR/leosar-YYYY-MM-DD.jsonl for leosar-observatory\n"
	        "  --leosar-freq HZ      LEOSAR downlink frequency (default 1544.5e6)\n"
	        "  --leosar-dc-notch HZ  LEOSAR acquisition DC notch half-width (auto: 400 Hz at DC, 0 offset)\n"
	        "  --leosar-chase N      LEOSAR Chase-II soft BCH order (default 8)\n"
	        "  --stats S        status records: one at start, one after a minute, then every S seconds;\n"
	        "                   the progress line on stderr then follows them instead of every block\n"
	        "  --diag-subthr    also emit near-miss FGB/SGB sub-threshold candidates (fgb_subthr/sgb_subthr)\n"
	        "  --version        print the version and exit\n");
}

// "utc" field for a time t (s) into the input, when the input has a start time. Samples a live
// input dropped before t count too: t runs on samples received, and UTC must not fall behind.
static double utc_fs;   // input sample rate, for the dropped samples
static void jb_utc(jbuf_t *b, double start_ms, double t) {
	if (start_ms <= 0) return;
	if (utc_fs > 0) t += (double)input_dropped_before((long long)(t * utc_fs)) / utc_fs;
	double ms = start_ms + t * 1000;
	time_t sec = (time_t)(ms / 1000);
	struct tm tm;
	gmtime_r(&sec, &tm);
	char ts[32];
	strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &tm);
	jb_printf(b, ", \"utc\": \"%s.%03d+00:00\"", ts, (int)fmod(ms, 1000));
}

static double mono_ms(void) {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

// Status record: what the receiver did over the last interval, so a quiet band still shows the
// receiver is up. Counts are totals since start; the dashboard takes differences.
static void emit_stat(const char *what, double start_ms, double t, const char *src, long long cand, long long acc,
                      long long sgb, long long dropped, double fs, double cpu_per_s,
                      double fgb_ms, double sgb_ms, double stall_ms, long long drop_windows, long long sgb_peaks) {
	jbuf_t b = {0};
	jb_printf(&b, "{\"kind\": \"%s\", \"t\": %.1f", what, t);
	jb_utc(&b, start_ms, t);
	if (src) { jb_raw(&b, ", \"src\": "); jb_str(&b, src); }
	// Records' UTC counts dropped samples (builds before this marker let UTC fall behind by the
	// samples dropped since start; the rollup corrects those from the status records).
	if (!strcmp(what, "start")) jb_raw(&b, ", \"utc_dropfix\": true, \"version\": \"" MEOSAR_VERSION "\"");
	jb_printf(&b, ", \"cand\": %lld, \"acc\": %lld, \"sgb\": %lld, \"dropped_s\": %.2f, \"cpu\": %.2f"
	          ", \"fgb_ms\": %.1f, \"sgb_ms\": %.1f, \"stall_ms\": %.1f, \"drop_windows\": %lld, \"sgb_peaks\": %lld}",
	          cand, acc, sgb, dropped / fs, cpu_per_s, fgb_ms, sgb_ms, stall_ms, drop_windows, sgb_peaks);
	out_emit(b.s);
	jb_free(&b);
}

static const char *tier(int a) { return a == 2 ? "single" : a == 1 ? "weak" : ""; }

static void emit(const fgb_rec_t *r, const fgb_rec_t *all, double t0_ms, int with_llr, int had_gap) {
	jbuf_t b = {0};
	char hex[40] = "";
	if (r->frame.nbits) fgb_hex(r->frame.bits, r->frame.nbits, hex);
	jb_printf(&b, "{\"t\": %.3f, \"band\": \"%s\"", r->t_frame, r->band);
	if (r->combined) {
		jb_printf(&b, ", \"combined\": %d, \"relays\": [", r->combined);
		for (int k = 0; k < r->combined; k++) {
			const fgb_rec_t *q = &all[r->relay_idx[k]];
			char qh[40] = "";
			if (q->accept && q->frame.nbits) fgb_hex(q->frame.bits, q->frame.nbits, qh);
			jb_printf(&b, "%s{\"band\": \"%s\", \"f_hz\": %.1f, \"ebn0\": %.2f, \"dt_ms\": %.2f, \"hex\": \"%s\"}", k ? ", " : "",
			          q->band ? q->band : "", q->f_hz, q->ebn0, 1e3 * (q->t_cw - r->t_cw), qh);
		}
		jb_raw(&b, "]");
	} else {
		jb_printf(&b, ", \"det_snr\": %.1f", r->det_snr);
	}
	jb_printf(&b, ", \"t_cw\": %.6f, \"f_hz\": %.1f", r->t_cw, r->f_hz);
	if (!r->combined)
		jb_printf(&b, ", \"fdot\": %.2f, \"cn0\": %.2f, \"selftest_sync\": %s, \"pol\": %d", r->fdot, r->cn0,
		          r->selftest_sync ? "true" : "false", r->pol);
	jb_printf(&b, ", \"ebn0\": %.2f, \"sync\": %.2f, \"ok\": %s, \"hex\": \"%s\", \"long\": %s", r->ebn0, r->sync,
	          r->frame.ok ? "true" : "false", hex, r->frame.long_frame ? "true" : "false");
	jb_printf(&b, ", \"cost\": %.2f, \"flips\": [%d, %d], \"reasons\": ", isfinite(r->frame.bch1_cost) ? r->frame.bch1_cost + r->frame.bch2_cost : -1.0,
	          r->frame.bch1_flips, r->frame.bch2_flips);
	jb_str(&b, r->frame.reasons);
	jb_printf(&b, ", \"pdf2\": \"%s\"", r->frame.pdf2 == 1 ? "ok" : r->frame.pdf2 == 2 ? "doubtful" : "none");
	jb_printf(&b, ", \"accept\": \"%s\"", tier(r->accept));
	if (had_gap) jb_raw(&b, ", \"gap\": true");
	jb_utc(&b, t0_ms, r->t_cw);
	if (with_llr && !r->combined) {
		jb_raw(&b, ", \"llr\": [");
		for (int i = 0; i < FGB_BITS; i++) jb_printf(&b, "%s%.1f", i ? ", " : "", r->llr[i]);
		jb_raw(&b, "]");
	}
	jb_raw(&b, "}");
	out_emit(b.s);
	jb_free(&b);
}

// Repeat combining results: a weak burst attributed to a known beacon (fgb_match), or a frame
// decoded from several weak bursts of one beacon (fgb_repeat, one entry per member burst).
static void emit_rep(const fgb_rep_t *o, double t0_ms, int had_gap) {
	jbuf_t b = {0};
	char hex[40] = "";
	fgb_hex(o->frame.bits, o->frame.nbits, hex);
	const fgb_rep_member_t *last = &o->mem[o->nmem - 1];
	jb_printf(&b, "{\"kind\": \"%s\", \"band\": \"%s\", \"t_cw\": %.6f, \"f_hz\": %.1f, \"ebn0\": %.2f",
	          o->kind == 1 ? "fgb_match" : "fgb_repeat", last->band, last->t_cw, last->f_hz, last->ebn0);
	jb_printf(&b, ", \"hex\": \"%s\", \"long\": %s", hex, o->frame.long_frame ? "true" : "false");
	if (o->kind == 1) {
		jb_printf(&b, ", \"z\": %.1f, \"z2\": %.1f, \"lodds\": %.1f", o->z, o->z2, o->lodds);
	} else {
		jb_printf(&b, ", \"flips\": [%d, %d], \"bursts\": %d, \"lodds\": %.1f, \"members\": [", o->frame.bch1_flips, o->frame.bch2_flips, o->bursts, o->lodds);
		for (int k = 0; k < o->nmem; k++) {
			const fgb_rep_member_t *m = &o->mem[k];
			jb_printf(&b, "%s{\"band\": \"%s\", \"t_cw\": %.6f, \"f_hz\": %.1f, \"ebn0\": %.2f, \"z\": %.1f, \"lodds\": %.1f", k ? ", " : "",
			          m->band, m->t_cw, m->f_hz, m->ebn0, m->z, m->lodds);
			jb_utc(&b, t0_ms, m->t_cw);
			jb_raw(&b, "}");
		}
		jb_raw(&b, "]");
	}
	if (had_gap) jb_raw(&b, ", \"gap\": true");
	jb_utc(&b, t0_ms, last->t_cw);
	jb_raw(&b, "}");
	out_emit(b.s);
	jb_free(&b);
}

static void emit_fgb_subthr(const fgb_subthr_t *s, double t0_ms, int had_gap) {
	jbuf_t b = {0};
	jb_printf(&b, "{\"kind\": \"fgb_subthr\", \"band\": \"%s\", \"t_cw\": %.6f, \"f_hz\": %.1f, "
	          "\"ebn0\": %.2f, \"sync\": %.2f, \"z_known\": %.2f, \"lodds\": %.1f, \"z_pair\": %.2f, \"best_id\": \"%s\"",
	          s->band, s->t_cw, s->f_hz, s->ebn0, s->sync, s->z_known, s->lodds, s->z_pair, s->best_id);
	if (had_gap) jb_raw(&b, ", \"gap\": true");
	jb_utc(&b, t0_ms, s->t_cw);
	jb_raw(&b, "}");
	out_emit(b.s);
	jb_free(&b);
}

static void emit_sgb_subthr(const sgb_subthr_t *s, double t0_ms, int had_gap) {
	jbuf_t b = {0};
	jb_printf(&b, "{\"kind\": \"sgb_subthr\", \"band\": \"%s\", \"t\": %.6f, \"f_hz\": %.1f, "
	          "\"acq_z\": %.2f, \"pre_z\": %.2f, \"ebn0\": %.2f, \"stage\": \"%s\"",
	          s->band, s->t, s->f_hz, s->acq_z, s->pre_z, s->ebn0, s->stage);
	if (had_gap) jb_raw(&b, ", \"gap\": true");
	jb_utc(&b, t0_ms, s->t);
	jb_raw(&b, "}");
	out_emit(b.s);
	jb_free(&b);
}

#define AHEAD_S 60.0

typedef struct {
	input_t *in;
	band_t *bands;
	int nb;
	leosar_worker_t *leo;
	double fs, f1;
	long long skip, total;     // input samples to skip first; to read in all (-1: no limit)
	long long processed_to;    // band index processing has finished with
	int eof;
	pthread_mutex_t mu;
	pthread_cond_t cv;
} reader_t;

static void *reader_main(void *arg) {
	reader_t *R = arg;
	const int CH = 65536;
	float *iq = malloc(sizeof(float) * 2 * CH);
	cf_t *xin = malloc(sizeof(cf_t) * CH), *yout = malloc(sizeof(cf_t) * (CH / D1 + 16));
	while (R->skip > 0 && !stop) {
		int k = R->in->read(R->in, iq, R->skip > CH ? CH : (int)R->skip);
		if (k <= 0) break;
		R->skip -= k;
	}
	long long done = 0;
	while (!stop) {
		long long want = R->total >= 0 ? R->total - done : CH;
		if (want <= 0) break;
		int k = R->in->read(R->in, iq, want < CH ? (int)want : CH);
		if (k <= 0) break;
		done += k;
		for (int i = 0; i < k; i++) xin[i] = iq[2 * i] + iq[2 * i + 1] * I;
		if (R->leo) leosar_worker_push(R->leo, xin, (size_t)k);
		pthread_mutex_lock(&R->mu);
		// back-pressure: stay at most AHEAD_S of band data ahead of what processing still needs
		while (!stop && R->nb && R->bands[0].len > (size_t)(AHEAD_S * R->f1)) pthread_cond_wait(&R->cv, &R->mu);
		for (int bi = 0; bi < R->nb; bi++) {
			band_t *b = &R->bands[bi];
			size_t w = chan_stream_push(b->cs, xin, (size_t)k, yout, CH / D1 + 16);
			if (b->len + w > b->cap) { b->cap = (b->len + w) * 2; b->buf = realloc(b->buf, sizeof(cf_t) * b->cap); }
			memcpy(b->buf + b->len, yout, sizeof(cf_t) * w);
			b->len += w;
		}
		pthread_cond_broadcast(&R->cv);
		pthread_mutex_unlock(&R->mu);
	}
	pthread_mutex_lock(&R->mu);
	R->eof = 1;
	pthread_cond_broadcast(&R->cv);
	pthread_mutex_unlock(&R->mu);
	free(iq); free(xin); free(yout);
	return NULL;
}

static void emit_sgb(const sgb_rec_t *r, double t0_ms, int had_gap) {
	jbuf_t b = {0};
	char hex[64] = "";
	if (r->ok || r->reasons[0]) sgb_hex(r->bits, hex);
	jb_printf(&b, "{\"kind\": \"sgb\", \"t\": %.6f, \"band\": \"%s\", \"f_hz\": %.1f, \"relays\": [", r->t, r->band, r->f_hz);
	for (int k = 0; k < r->nrelay; k++)
		jb_printf(&b, "%s{\"f_hz\": %.1f, \"dt_ms\": %.2f, \"ebn0\": %.2f, \"pre_z\": %.1f, \"alone\": %s}", k ? ", " : "",
		          r->rf[k], r->rdt_ms[k], r->reb[k], r->rpz[k], r->ralone[k] ? "true" : "false");
	jb_printf(&b, "], \"ok\": %s, \"how\": \"", r->ok ? "true" : "false");
	if (r->hard) jb_printf(&b, "hard %d errors", r->nerr);
	else if (r->flips >= 0) jb_printf(&b, "chase %d flips", r->flips);
	else jb_raw(&b, "fail");
	jb_printf(&b, "\", \"hex\": \"%s\", \"accept\": \"%s\", \"reasons\": ", hex, tier(r->accept));
	jb_str(&b, r->reasons);
	if (had_gap) jb_raw(&b, ", \"gap\": true");
	jb_utc(&b, t0_ms, r->t);
	jb_raw(&b, "}");
	out_emit(b.s);
	jb_free(&b);
}

int main(int argc, char **argv) {
	const char *inspec = NULL, *fmt = NULL, *gain = NULL, *bands_s = "galileo,glonass";
	int rate_set = 0;
	double center = 1544.5e6, rate = 2.5e6, start = 0, dur = -1, thr = 13;
	int L = 10, combine = 1, bias = 0, quiet = 0, with_llr = 1, do_sgb = 1, sgb_threads = 4;
	double sgb_span = 8000, sgb_thr = 20, sgb_prez = 7, stats_s = 0, repeat_win = 1200;
	int do_repeat = 1, fgb_threads = 0, diag_subthr = 0;
	const char *leosar_archive = NULL;
	double leosar_freq = 1544.5e6, leosar_dc_notch = -1.0;
	int leosar_chase = 8;
	static struct option lo[] = {
		{"start", 1, 0, 1}, {"dur", 1, 0, 2}, {"bands", 1, 0, 3}, {"thr", 1, 0, 4}, {"L", 1, 0, 5},
		{"no-combine", 0, 0, 6}, {"no-llr", 0, 0, 7}, {"no-sgb", 0, 0, 8}, {"sgb-threads", 1, 0, 9},
		{"sgb-span", 1, 0, 10}, {"sgb-thr", 1, 0, 11}, {"sgb-prez", 1, 0, 12}, {"archive", 1, 0, 13}, {"stats", 1, 0, 14}, {"no-repeat", 0, 0, 15}, {"repeat-window", 1, 0, 16}, {"fgb-threads", 1, 0, 17}, {"diag-subthr", 0, 0, 18}, {"leosar-archive", 1, 0, 19}, {"leosar-freq", 1, 0, 20}, {"leosar-dc-notch", 1, 0, 21}, {"leosar-chase", 1, 0, 22}, {"help", 0, 0, 'h'}, {"version", 0, 0, 'V'}, {0, 0, 0, 0}};
	int o;
	while ((o = getopt_long(argc, argv, "i:F:c:s:g:bu:qhV", lo, NULL)) != -1) {
		switch (o) {
		case 'i': inspec = optarg; break;
		case 'F': fmt = optarg; break;
		case 'c': center = atof(optarg); break;
		case 's': rate = atof(optarg); rate_set = 1; break;
		case 'g': gain = optarg; break;
		case 'b': bias = 1; break;
		case 'u': if (out_add_udp(optarg)) return 1; break;
		case 'q': quiet = 1; break;
		case 1: start = atof(optarg); break;
		case 2: dur = atof(optarg); break;
		case 3: bands_s = optarg; break;
		case 4: thr = atof(optarg); break;
		case 5: L = atoi(optarg); if (L < 0 || L > 16) { fprintf(stderr, "--L must be in 0..16\n"); return 1; } break;
		case 6: combine = 0; break;
		case 7: with_llr = 0; break;
		case 8: do_sgb = 0; break;
		case 9: sgb_threads = atoi(optarg); break;
		case 10: sgb_span = atof(optarg); break;
		case 11: sgb_thr = atof(optarg); break;
		case 12: sgb_prez = atof(optarg); break;
		case 13: if (out_set_archive(optarg)) return 1; break;
		case 14: stats_s = atof(optarg); break;
		case 15: do_repeat = 0; break;
		case 16: repeat_win = atof(optarg); break;
		case 17: fgb_threads = atoi(optarg); break;
		case 18: diag_subthr = 1; break;
		case 19: leosar_archive = optarg; break;
		case 20: leosar_freq = atof(optarg); break;
		case 21: leosar_dc_notch = atof(optarg); break;
		case 22: leosar_chase = atoi(optarg); if (leosar_chase < 0 || leosar_chase > 16) { fprintf(stderr, "--leosar-chase must be in 0..16\n"); return 1; } break;
		case 'V': printf("meosar-rx %s\n", MEOSAR_VERSION); return 0;
		default: usage(); return o == 'h' ? 0 : 1;
		}
	}
	if (!inspec) { usage(); return 1; }
	fgb_init();
	input_t *in;
	if (input_is_live(inspec)) {
		// An RTL dongle drops samples at 2.5 MS/s (not a clean divide of its 28.8 MHz crystal) and
		// is clean at 2.56, which still leaves each band stream (fs/20) room for its 126 kHz.
		if (!rate_set && !strncmp(inspec, "rtl_tcp", 7)) rate = 2.56e6;
		double half_span = fmax(0.5e6, fmax(fabs(1544.96e6 - center), fabs(1544.04e6 - center)) + 50e3);
		live_opts_t lo2 = {.center_hz = center, .rate = rate, .half_span = half_span, .gain = gain, .bias = bias};
		in = input_open_live(inspec, &lo2);
	} else {
		in = input_open_file(inspec, fmt ? iq_format_parse(fmt) : -1);
	}
	if (!in) return 1;
	if (!in->rate) in->rate = rate;
	if (!in->center_hz) in->center_hz = center;
	double fs = in->rate, fc = in->center_hz, f1 = fs / D1;
	utc_fs = fs;
	out_init(!quiet);
	signal(SIGINT, on_sig);
	signal(SIGTERM, on_sig);

	band_t bands[3];
	int nb = 0;
	char tmp[64];
	snprintf(tmp, sizeof tmp, "%s", bands_s);
	for (char *tok = strtok(tmp, ","); tok && nb < 3; tok = strtok(NULL, ",")) {
		band_t *b = &bands[nb];
		memset(b, 0, sizeof *b);
		if (!strcmp(tok, "galileo")) { b->name = "galileo"; b->lo = 1544.04e6; b->hi = 1544.16e6; }
		else if (!strcmp(tok, "glonass")) { b->name = "glonass"; b->lo = 1544.84e6; b->hi = 1544.96e6; }
		else if (!strcmp(tok, "quiet")) { b->name = "quiet"; b->lo = 1543.69e6; b->hi = 1543.81e6; }
		else { fprintf(stderr, "unknown band %s\n", tok); return 1; }
		if (b->lo < fc - fs / 2 || b->hi > fc + fs / 2) { fprintf(stderr, "band %s outside the input\n", tok); continue; }
		b->mid = (b->lo + b->hi) / 2;
		b->cs = chan_stream_new(fs, b->mid - fc, D1, (b->hi - b->lo) * 1.05);
		nb++;
	}
	fprintf(stderr, "meosar-rx: %s, %.0f S/s at %.4f MHz, %d band(s), threshold %.1f dB, Chase L=%d%s%s\n",
	        in->name, fs, fc / 1e6, nb, thr, L, combine ? ", relay combining" : "", do_sgb ? ", SGB" : "");
	if (stats_s > 0) emit_stat("start", in->start_ms, start, in->name, 0, 0, 0, 0, fs, 0, 0, 0, 0, 0, 0);
	double next_stat = start + fmin(60, stats_s);   // the first after a minute, so a fresh start shows soon
	fgb_repeat_t *rpt = do_repeat ? fgb_repeat_new(repeat_win, L) : NULL;
	fgb_rep_t *reps = malloc(sizeof(fgb_rep_t) * 256);
	fgb_subthr_t *fgb_subs = diag_subthr ? malloc(sizeof(fgb_subthr_t) * 512) : NULL;
	long long n_rep = 0;
	sgb_acq_t *acq = do_sgb ? sgb_acq_new(f1, sgb_span, sgb_threads) : NULL;
	sgb_rec_t *srecs = malloc(sizeof(sgb_rec_t) * 256);
	sgb_subthr_t *sgb_subs = diag_subthr ? malloc(sizeof(sgb_subthr_t) * 256) : NULL;
	long long n_sgb = 0, n_sgb_peaks = 0, drop_windows = 0, prev_dropped = 0;
	double tot_fgb_ms = 0, tot_sgb_ms = 0, tot_stall_ms = 0;

	leosar_worker_t *leo = NULL;
	if (leosar_archive) {
		leosar_worker_cfg_t lcfg = {
			.archive_dir = leosar_archive,
			.fs = fs,
			.center_hz = fc,
			.downlink_hz = leosar_freq,
			.dc_notch_hz = leosar_dc_notch,
			.chase_L = leosar_chase,
			.live = in->live,
			.start_ms = in->start_ms,
			.start_offset_s = start
		};
		leo = leosar_worker_new(&lcfg);
		if (!leo) { in->close(in); out_close(); return 1; }
	}

	// Reader thread: pulls the input continuously and channelises it into the band streams, so a
	// live SDR is never left waiting while a block is being processed. It stays at most AHEAD_S of
	// band data ahead of processing (for files this is the back-pressure; for live input, falling
	// that far behind means dropped samples, which are counted).
	reader_t R = {.in = in, .bands = bands, .nb = nb, .leo = leo, .fs = fs, .f1 = f1,
	              .skip = (long long)(start * fs),
	              .total = dur > 0 ? (long long)(dur * fs) : -1};
	pthread_mutex_init(&R.mu, NULL);
	pthread_cond_init(&R.cv, NULL);
	pthread_t rth;
	pthread_create(&rth, NULL, reader_main, &R);

	double t_block = start, blk = 8.0, t_end = dur > 0 ? start + dur : INFINITY;
	int cap = 4096;
	fgb_rec_t *recs = malloc(sizeof(fgb_rec_t) * cap);
	if (fgb_threads <= 0) {
		long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
		fgb_threads = ncpu < 1 ? 1 : ncpu > 4 ? 4 : (int)ncpu;
	}
	pool_t pool;
	pool_init(&pool, fgb_threads);
	fgb_work_t W = {.bands = bands, .f1 = f1, .thr = thr, .L = L};
	for (int bi = 0; bi < nb; bi++) W.cands[bi] = malloc(sizeof(cand_t) * 4096);
	int jcap = 0;
	long long n_cand = 0, n_acc = 0;
	cf_t *loc[3] = {0};
	size_t loc_cap[3] = {0};
	clock_t tic = clock();
	struct timespec w0;
	clock_gettime(CLOCK_MONOTONIC, &w0);
	while (!stop && t_block < t_end - 1.0) {
		long long need_end = (long long)((t_block + blk + POST - start) * f1);   // band index (rel. to start)
		double t_wait0 = mono_ms();
		pthread_mutex_lock(&R.mu);
		while (!R.eof && !stop && nb > 0 && bands[0].base + (long long)bands[0].len < need_end)
			pthread_cond_wait(&R.cv, &R.mu);
		int eof = R.eof && bands[0].base + (long long)bands[0].len < need_end;
		double t_stop = t_block + blk;
		if (eof) t_stop = start + (double)(bands[0].base + (long long)bands[0].len) / f1 - POST;
		if (t_stop > t_end) t_stop = t_end;
		// snapshot each band from its base up to the block end
		long long base[3];
		size_t len[3];
		for (int bi = 0; bi < nb; bi++) {
			band_t *b = &bands[bi];
			base[bi] = b->base;
			len[bi] = b->len;
			if (!eof && (long long)len[bi] > need_end - b->base) len[bi] = (size_t)(need_end - b->base);
			if (len[bi] > loc_cap[bi]) { loc_cap[bi] = len[bi] + len[bi] / 2; loc[bi] = realloc(loc[bi], sizeof(cf_t) * loc_cap[bi]); }
			memcpy(loc[bi], b->buf, sizeof(cf_t) * len[bi]);
		}
		long long dropped = input_dropped;
		pthread_mutex_unlock(&R.mu);
		tot_stall_ms += mono_ms() - t_wait0;
		int had_gap = dropped > prev_dropped;
		if (had_gap) { drop_windows++; prev_dropped = dropped; }
		if (t_stop <= t_block) break;

		// Detection, one job per band; then every candidate of this block demodulated, one job each.
		// Both in parallel (the pool); the records are then taken in band and candidate order, so
		// the output is the same as one thread's.
		double t_fgb0 = mono_ms();
		double t_y0s[3];
		for (int bi = 0; bi < nb; bi++) t_y0s[bi] = start + (double)base[bi] / f1;
		W.loc = loc; W.len = len; W.t_y0 = t_y0s;
		pool_run(&pool, detect_job, &W, nb);
		int nj = 0;
		for (int bi = 0; bi < nb; bi++) nj += W.nc[bi];
		if (nj > jcap) {
			jcap = nj + nj / 2;
			W.jb = realloc(W.jb, sizeof(int) * jcap); W.jc = realloc(W.jc, sizeof(int) * jcap);
			W.jrec = realloc(W.jrec, sizeof(fgb_rec_t) * jcap); W.jok = realloc(W.jok, (size_t)jcap);
		}
		nj = 0;
		for (int bi = 0; bi < nb; bi++)
			for (int c = 0; c < W.nc[bi]; c++) {
				if (W.cands[bi][c].t < t_block || W.cands[bi][c].t >= t_stop) continue;   // owned by another block
				W.jb[nj] = bi; W.jc[nj] = c; nj++;
			}
		pool_run(&pool, demod_job, &W, nj);

		int nrec = 0, j = 0;
		for (int bi = 0; bi < nb; bi++) {
			band_t *b = &bands[bi];
			for (; j < nj && W.jb[j] == bi; j++) {
				if (nrec >= cap - 64) continue;
				if (!W.jok[j]) continue;
				recs[nrec] = W.jrec[j];
				recs[nrec].det_snr = W.cands[bi][W.jc[j]].snr_db;
				recs[nrec].band = b->name;
				nrec++;
			}
		}
		n_cand += nrec;
		// Combine relays across all active SAR bands (same-band <= 40 ms, cross-constellation <= 70 ms
		// with positive BCH-1 soft correlation), then emit and feed into repeat combining.
		if (combine) nrec = fgb_combine_relays(recs, nrec, cap, L);
		for (int k = 0; k < nrec; k++) {
			emit(&recs[k], recs, in->start_ms, with_llr, had_gap);
			n_acc += recs[k].accept > 0;
		}
		if (rpt) {
			int nsub_f = 0;
			int nr = fgb_repeat_block_diag(rpt, recs, nrec, reps, 256,
			                               fgb_subs, diag_subthr ? 512 : 0, diag_subthr ? &nsub_f : NULL);
			for (int k = 0; k < nr; k++) emit_rep(&reps[k], in->start_ms, had_gap);
			for (int k = 0; k < nsub_f; k++) emit_fgb_subthr(&fgb_subs[k], in->start_ms, had_gap);
			n_rep += nr;
		}
		tot_fgb_ms += mono_ms() - t_fgb0;
		if (acq) {
			for (int bi = 0; bi < nb; bi++) {
				band_t *b = &bands[bi];
				double t_y0 = t_y0s[bi];
				double t_sgb0 = mono_ms();
				int nsub_s = 0, npk = 0;
				int ns = sgb_process_block_diag(acq, loc[bi], len[bi], f1, b->mid, t_y0, t_block, t_stop, sgb_thr, sgb_prez,
				                                srecs, 256, sgb_subs, diag_subthr ? 256 : 0, diag_subthr ? &nsub_s : NULL, &npk);
				tot_sgb_ms += mono_ms() - t_sgb0;
				n_sgb_peaks += npk;
				for (int k = 0; k < ns; k++) {
					srecs[k].band = b->name;
					emit_sgb(&srecs[k], in->start_ms, had_gap);
					n_sgb += srecs[k].accept > 0;
				}
				for (int k = 0; k < nsub_s; k++) {
					sgb_subs[k].band = b->name;
					emit_sgb_subthr(&sgb_subs[k], in->start_ms, had_gap);
				}
			}
		}
		// advance and trim what no later block needs
		t_block = t_stop;
		long long keep_from = (long long)((t_block - PRE - start) * f1);
		pthread_mutex_lock(&R.mu);
		for (int bi = 0; bi < nb; bi++) {
			band_t *b = &bands[bi];
			if (keep_from > b->base) {
				size_t drop = (size_t)(keep_from - b->base);
				if (drop > b->len) drop = b->len;
				memmove(b->buf, b->buf + drop, sizeof(cf_t) * (b->len - drop));
				b->len -= drop;
				b->base += (long long)drop;
			}
		}
		R.processed_to = keep_from;
		pthread_cond_broadcast(&R.cv);
		size_t ahead = nb ? bands[0].len : 0;
		pthread_mutex_unlock(&R.mu);
		struct timespec w1;
		clock_gettime(CLOCK_MONOTONIC, &w1);
		double wall = (w1.tv_sec - w0.tv_sec) + 1e-9 * (w1.tv_nsec - w0.tv_nsec);
		double cpu = (double)(clock() - tic) / CLOCKS_PER_SEC;
		int report = stats_s <= 0 || t_block >= next_stat || eof;
		if (stats_s > 0 && report) {
			emit_stat("stat", in->start_ms, t_block, NULL, n_cand, n_acc, n_sgb, dropped, fs, cpu / fmax(t_block - start, 1e-9),
			          tot_fgb_ms, tot_sgb_ms, tot_stall_ms, drop_windows, n_sgb_peaks);
			next_stat += stats_s * ceil((t_block - next_stat + 1e-9) / stats_s);
		}
		if (report) {
			fprintf(stderr, "[%7.1f s] FGB candidates %lld accepted %lld, repeats %lld, SGB accepted %lld (peaks %lld)",
			        t_block, n_cand, n_acc, n_rep, n_sgb, n_sgb_peaks);
			if (leo) {
				long long lm = 0, lb = 0, ld = 0;
				leosar_worker_stats(leo, &lm, &lb, &ld);
				fprintf(stderr, ", LEOSAR msgs %lld (blocks %lld%s)", lm, lb, ld ? ", dropped" : "");
			}
			fprintf(stderr, "  fgb %.0fms sgb %.0fms stall %.0fms  cpu %.2f core-s/s, wall %.2fx real time, buffered %.1f s%s",
			        tot_fgb_ms, tot_sgb_ms, tot_stall_ms,
			        cpu / fmax(t_block - start, 1e-9), (t_block - start) / fmax(wall, 1e-9),
			        (double)ahead / f1, dropped ? "" : "\n");
		}
		if (report && dropped) fprintf(stderr, "  DROPPED %lld samples (%.2f s, %lld windows)\n", dropped, dropped / fs, drop_windows);
		if (eof) break;
	}
	stop = 1;
	pthread_mutex_lock(&R.mu);
	pthread_cond_broadcast(&R.cv);
	pthread_mutex_unlock(&R.mu);
	in->close(in);
	pthread_join(rth, NULL);
	if (leo) leosar_worker_finish(leo);
	pool_free(&pool);
	out_close();
	return 0;
}
