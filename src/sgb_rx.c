// SPDX-License-Identifier: GPL-3.0-or-later
#include "sgb_rx.h"

#include <fftw3.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "fgb.h"   // MID table

#define TC (1.0 / SGB_CHIP_RATE)
#define NSEG SGB_PRE_BITS
#define MDFT 32
#define ACQ_DEC 2
#define TN 4096          // tile FFT length
#define KTILE 8          // lags kept per tile and bin for the coherent stage (matches full-coherent sensitivity)
#define BIN_STEP 10      // coarse frequency bin = 10 tile-FFT bins (152.6 Hz at 62.5 kS/s)

typedef struct { double p, sum; long cnt; int lag; double f; } binbest_t;

typedef struct {
	fftwf_complex *X;        // NSEG x TN
	fftwf_complex *in;       // TN
	fftwf_complex *Zt;       // NSEG x TN (IFFT outputs written directly here)
	float *Nc;               // T
	float *Nsub;             // T/4 + 4
	binbest_t *loc;          // nbins
} sgb_wbuf_t;

struct sgb_acq {
	double fs_in, fs, seg_T, span;
	int ntaps, Ls, T, threads, nbins, npre;
	float *h;
	int o[NSEG];             // segment start, samples from the preamble start
	fftwf_complex *S;        // NSEG x TN conjugate spectra of the short segment replicas
	fftwf_plan fwd, inv;
	int *sh;                 // bin shift in tile-FFT bins
	double *fb;              // bin frequency, Hz
	double complex *corr;    // nbins x NSEG: exp(-j 2pi fb o_j / fs), absolute phase reference
	double complex tw[MDFT][NSEG];
	float *xd;               // decimated block
	size_t nd, xcap;
	// Persistent worker pool & per-worker scratch buffers
	sgb_wbuf_t *wbuf;
	pthread_t th[32];
	int nth, quit, gen, busy;
	atomic_int next;
	int cur_nlag, cur_ntiles;
	binbest_t *cur_res;
	pthread_mutex_t mu;
	pthread_cond_t go, done;
};

static void sgb_acq_run_worker(sgb_acq_t *a, int wid);

static void *sgb_pool_main(void *arg) {
	void **p = arg;
	sgb_acq_t *a = p[0];
	int wid = (int)(intptr_t)p[1];
	free(p);
	int seen = 0;
	pthread_mutex_lock(&a->mu);
	for (;;) {
		while (!a->quit && a->gen == seen) pthread_cond_wait(&a->go, &a->mu);
		if (a->quit) break;
		seen = a->gen;
		pthread_mutex_unlock(&a->mu);
		sgb_acq_run_worker(a, wid);
		pthread_mutex_lock(&a->mu);
		if (--a->busy == 0) pthread_cond_signal(&a->done);
	}
	pthread_mutex_unlock(&a->mu);
	return NULL;
}

sgb_acq_t *sgb_acq_new(double fs_in, double span_hz, int threads) {
	sgb_init();
	sgb_acq_t *a = calloc(1, sizeof *a);
	a->fs_in = fs_in;
	a->fs = fs_in / ACQ_DEC;
	a->threads = threads < 1 ? 1 : threads > 32 ? 32 : threads;
	a->seg_T = SGB_CHIPS_PER_BIT * TC;
	a->ntaps = 63;
	a->h = fir_lowpass(a->ntaps, 0.45 * a->fs, fs_in, 8.0);
	double S = a->seg_T * a->fs;                       // samples per segment (fractional)
	a->Ls = (int)ceil(S) + 2;
	a->T = TN - a->Ls + 1;
	a->npre = (int)ceil(NSEG * S) + 2;
	const float *ci = sgb_chips_i(SGB_NORMAL), *cq = sgb_chips_q(SGB_NORMAL);
	a->S = fftwf_malloc(sizeof(fftwf_complex) * (size_t)NSEG * TN);
	fftwf_complex *tmp = fftwf_malloc(sizeof(fftwf_complex) * TN), *tmp2 = fftwf_malloc(sizeof(fftwf_complex) * TN);
	fftw_plan_lock();
	a->fwd = fftwf_plan_dft_1d(TN, tmp, tmp2, FFTW_FORWARD, FFTW_MEASURE);
	a->inv = fftwf_plan_dft_1d(TN, tmp, tmp2, FFTW_BACKWARD, FFTW_MEASURE);
	fftw_plan_unlock();
	for (int j = 0; j < NSEG; j++) {
		a->o[j] = (int)floor(j * S);
		float *g = (float *)tmp;
		memset(tmp, 0, sizeof(fftwf_complex) * TN);
		int lo = j * SGB_CHIPS_PER_BIT, hi = lo + SGB_CHIPS_PER_BIT;
		for (int m = 0; m < a->Ls; m++) {
			double t = (a->o[j] + m) / a->fs;
			int ki = (int)(t / TC), kq = (int)floor(t / TC - 0.5);
			if (ki >= lo && ki < hi) g[2 * m] += ci[ki];
			if (kq >= lo && kq < hi) g[2 * m + 1] += cq[kq];
		}
		fftwf_complex *Sj = a->S + (size_t)j * TN;
		fftwf_execute_dft(a->fwd, tmp, Sj);
		float *p = (float *)Sj;
		for (int k = 0; k < TN; k++) p[2 * k + 1] = -p[2 * k + 1];
	}
	fftwf_free(tmp); fftwf_free(tmp2);
	double fres = a->fs / TN;
	int B = (int)floor(span_hz / (BIN_STEP * fres));
	a->nbins = 2 * B + 1;
	a->sh = malloc(sizeof(int) * a->nbins);
	a->fb = malloc(sizeof(double) * a->nbins);
	a->corr = malloc(sizeof(double complex) * a->nbins * NSEG);
	for (int b = 0; b < a->nbins; b++) {
		a->sh[b] = (b - B) * BIN_STEP;
		a->fb[b] = a->sh[b] * fres;
		for (int j = 0; j < NSEG; j++) a->corr[b * NSEG + j] = cexp(-I * 2 * M_PI * a->fb[b] * a->o[j] / a->fs);
	}
	for (int m = 0; m < MDFT; m++)
		for (int j = 0; j < NSEG; j++) a->tw[m][j] = cexp(-I * 2 * M_PI * m * j / MDFT);
	a->span = span_hz;
	a->wbuf = calloc((size_t)a->threads, sizeof(sgb_wbuf_t));
	for (int w = 0; w < a->threads; w++) {
		a->wbuf[w].X = fftwf_malloc(sizeof(fftwf_complex) * (size_t)NSEG * TN);
		a->wbuf[w].in = fftwf_malloc(sizeof(fftwf_complex) * TN);
		a->wbuf[w].Zt = fftwf_malloc(sizeof(fftwf_complex) * (size_t)NSEG * TN);
		a->wbuf[w].Nc = malloc(sizeof(float) * (size_t)a->T);
		a->wbuf[w].Nsub = malloc(sizeof(float) * (size_t)(a->T / 4 + 4));
		a->wbuf[w].loc = malloc(sizeof(binbest_t) * (size_t)a->nbins);
	}
	pthread_mutex_init(&a->mu, NULL);
	pthread_cond_init(&a->go, NULL);
	pthread_cond_init(&a->done, NULL);
	for (int w = 1; w < a->threads; w++) {
		void **arg = malloc(2 * sizeof(void *));
		arg[0] = a; arg[1] = (void *)(intptr_t)w;
		if (!pthread_create(&a->th[a->nth], NULL, sgb_pool_main, arg)) a->nth++;
		else free(arg);
	}
	return a;
}

double sgb_acq_span(const sgb_acq_t *a) { return 1.9; }

void sgb_acq_free(sgb_acq_t *a) {
	if (!a) return;
	pthread_mutex_lock(&a->mu);
	a->quit = 1;
	pthread_cond_broadcast(&a->go);
	pthread_mutex_unlock(&a->mu);
	for (int i = 0; i < a->nth; i++) pthread_join(a->th[i], NULL);
	pthread_mutex_destroy(&a->mu);
	pthread_cond_destroy(&a->go);
	pthread_cond_destroy(&a->done);
	for (int w = 0; w < a->threads; w++) {
		fftwf_free(a->wbuf[w].X); fftwf_free(a->wbuf[w].in); fftwf_free(a->wbuf[w].Zt);
		free(a->wbuf[w].Nc); free(a->wbuf[w].Nsub); free(a->wbuf[w].loc);
	}
	free(a->wbuf);
	fftwf_free(a->S);
	fftwf_destroy_plan(a->fwd); fftwf_destroy_plan(a->inv);
	free(a->h); free(a->sh); free(a->fb); free(a->corr); free(a->xd); free(a);
}

static float kth_f(float *a, int n, int k) {
	int lo = 0, hi = n - 1;
	while (lo < hi) {
		float p = a[(lo + hi) / 2];
		int i = lo, j = hi;
		while (i <= j) {
			while (a[i] < p) i++;
			while (a[j] > p) j--;
			if (i <= j) { float t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
		}
		if (k <= j) hi = j;
		else if (k >= i) lo = i;
		else return a[k];
	}
	return a[k];
}

static inline void cmul_seg(const float * __restrict__ x, const float * __restrict__ s,
                            float * __restrict__ p, int n) {
	for (int k = 0; k < n; k++) {
		float xr = x[2 * k], xi = x[2 * k + 1];
		float sr = s[2 * k], si = s[2 * k + 1];
		p[2 * k]     = xr * sr - xi * si;
		p[2 * k + 1] = xr * si + xi * sr;
	}
}

static void sgb_acq_run_worker(sgb_acq_t *a, int wid) {
	sgb_wbuf_t *wb = &a->wbuf[wid];
	int T = a->T, nb = a->nbins;
	fftwf_complex *X = wb->X, *in = wb->in, *Zt = wb->Zt;
	float *Nc = wb->Nc, *Nsub = wb->Nsub;
	binbest_t *loc = wb->loc;
	memset(loc, 0, sizeof(binbest_t) * (size_t)nb);
	for (;;) {
		int ti = atomic_fetch_add(&a->next, 1);
		if (ti >= a->cur_ntiles) break;
		int L0 = ti * T, nt = a->cur_nlag - L0 < T ? a->cur_nlag - L0 : T;
		for (int j = 0; j < NSEG; j++) {
			float *ip = (float *)in;
			long s0 = (long)L0 + a->o[j];
			long avail = (long)a->nd - s0;
			int ncopy = avail <= 0 ? 0 : avail >= TN ? TN : (int)avail;
			if (ncopy > 0) memcpy(ip, a->xd + 2 * s0, sizeof(float) * 2 * (size_t)ncopy);
			if (ncopy < TN) memset(ip + 2 * ncopy, 0, sizeof(float) * 2 * (size_t)(TN - ncopy));
			fftwf_execute_dft(a->fwd, in, X + (size_t)j * TN);
		}
		for (int b = 0; b < nb; b++) {
			int sh = (a->sh[b] + TN) & (TN - 1);
			int n1 = TN - sh;
			memset(Nc, 0, sizeof(float) * (size_t)nt);
			for (int j = 0; j < NSEG; j++) {
				const float *Xj = (const float *)(X + (size_t)j * TN);
				const float *Sj = (const float *)(a->S + (size_t)j * TN);
				float *P = (float *)in;
				cmul_seg(Xj + 2 * sh, Sj, P, n1);
				if (sh > 0) cmul_seg(Xj, Sj + 2 * n1, P + 2 * n1, sh);
				fftwf_complex *Zj_c = Zt + (size_t)j * TN;
				fftwf_execute_dft(a->inv, in, Zj_c);
				const float * __restrict__ zz = (const float *)Zj_c;
				float * __restrict__ nc = Nc;
				for (int l = 0; l < nt; l++) {
					float r = zz[2 * l], im = zz[2 * l + 1];
					nc[l] += r * r + im * im;
				}
			}
			// Masked baseline first (reads Nc before in-place peak suppression).
			int ns = 0;
			float nmax = 0;
			for (int l = 0; l < nt; l += 4) if (Nc[l] > nmax) nmax = Nc[l];
			float zcut = 0.05f * nmax;
			for (int l = 0; l < nt; l += 4) if (Nc[l] > zcut) Nsub[ns++] = Nc[l];
			double sum = 0;
			long cnt = 0;
			if (ns >= 16) {
				float med = kth_f(Nsub, ns, ns / 2);
				float lo_c = 0.05f * med, hi_c = 2.0f * med;
				for (int l = 0; l < nt; l++)
					if (Nc[l] > lo_c && Nc[l] <= hi_c) { sum += Nc[l]; cnt++; }
			}
			if (cnt < 16) {
				sum = 0;
				for (int l = 0; l < nt; l++) sum += Nc[l];
				cnt = nt;
			}
			loc[b].sum += sum;
			loc[b].cnt += cnt;
			// Best KTILE lags of Nc, at least 3 lags apart, via 64-lag block maxima (exact match).
			const int BS = 64;
			int nblk = (nt + BS - 1) / BS;
			float bmax[64];
			int bidx[64];
			for (int bk = 0; bk < nblk; bk++) {
				int lo = bk * BS, hi = lo + BS;
				if (hi > nt) hi = nt;
				float mv = -1.0f; int mi = lo;
				for (int l = lo; l < hi; l++) if (Nc[l] > mv) { mv = Nc[l]; mi = l; }
				bmax[bk] = mv; bidx[bk] = mi;
			}
			int pick[KTILE], np = 0;
			for (int q = 0; q < KTILE; q++) {
				float bv = -1.0f; int bbk = -1;
				for (int bk = 0; bk < nblk; bk++) if (bmax[bk] > bv) { bv = bmax[bk]; bbk = bk; }
				if (bbk < 0 || bv < 0.0f) break;
				int bi = bidx[bbk];
				pick[np++] = bi;
				int zlo = bi - 2 < 0 ? 0 : bi - 2;
				int zhi = bi + 2 >= nt ? nt - 1 : bi + 2;
				for (int l = zlo; l <= zhi; l++) Nc[l] = -1.0f;
				for (int bk = zlo / BS; bk <= zhi / BS; bk++) {
					int lo = bk * BS, hi = lo + BS;
					if (hi > nt) hi = nt;
					float mv = -1.0f; int mi = -1;
					for (int l = lo; l < hi; l++) if (Nc[l] > mv) { mv = Nc[l]; mi = l; }
					bmax[bk] = mv; bidx[bk] = mi;
				}
			}
			// Apply per-segment phase reference a->corr only on the KTILE picked lags.
			for (int q = 0; q < np; q++) {
				int l = pick[q];
				double complex zc[NSEG];
				for (int j = 0; j < NSEG; j++) {
					const float *Zj = (const float *)(Zt + (size_t)j * TN);
					float r = Zj[2 * l], im = Zj[2 * l + 1];
					float cr = (float)creal(a->corr[b * NSEG + j]), cim = (float)cimag(a->corr[b * NSEG + j]);
					zc[j] = (r * cr - im * cim) + I * (r * cim + im * cr);
				}
				for (int m = 0; m < MDFT; m++) {
					double complex y = 0;
					for (int j = 0; j < NSEG; j++) y += zc[j] * a->tw[m][j];
					double p = creal(y) * creal(y) + cimag(y) * cimag(y);
					if (p > loc[b].p) {
						int mf = m < MDFT / 2 ? m : m - MDFT;
						loc[b].p = p; loc[b].lag = L0 + l; loc[b].f = a->fb[b] + mf / (MDFT * a->seg_T);
					}
				}
			}
		}
	}
	pthread_mutex_lock(&a->mu);
	for (int b = 0; b < nb; b++) {
		a->cur_res[b].sum += loc[b].sum;
		a->cur_res[b].cnt += loc[b].cnt;
		if (loc[b].p > a->cur_res[b].p) { a->cur_res[b].p = loc[b].p; a->cur_res[b].lag = loc[b].lag; a->cur_res[b].f = loc[b].f; }
	}
	pthread_mutex_unlock(&a->mu);
}

static int by_z(const void *x, const void *y) {
	double d = ((const sgb_peak_t *)y)->z - ((const sgb_peak_t *)x)->z;
	return (d > 0) - (d < 0);
}

int sgb_acq_search(sgb_acq_t *a, const cf_t *x, size_t n, double t_max, sgb_peak_t *out, int max) {
	size_t nd = n / ACQ_DEC;
	if (nd > a->xcap) { a->xcap = nd; a->xd = realloc(a->xd, sizeof(float) * 2 * nd); }
	a->nd = nd;
	int ntaps = a->ntaps, c = (ntaps - 1) / 2;
	const float * __restrict__ h = a->h;
	const float * __restrict__ xf = (const float *)x;
	float * __restrict__ xd = a->xd;
	// Interior samples [k_lo, k_hi) are completely in-bounds so the FIR loop runs branchless.
	size_t k_lo = (size_t)((ntaps - 1 - c + ACQ_DEC - 1) / ACQ_DEC);
	size_t k_hi = n > (size_t)c ? (n - 1 - (size_t)c) / ACQ_DEC + 1 : 0;
	if (k_lo > nd) k_lo = nd;
	if (k_hi > nd) k_hi = nd;
	if (k_hi < k_lo) k_hi = k_lo;
	for (size_t k = 0; k < k_lo; k++) {
		float re = 0, im = 0;
		for (int j = 0; j < ntaps; j++) {
			long idx = (long)k * ACQ_DEC + c - j;
			if (idx < 0 || idx >= (long)n) continue;
			re += h[j] * xf[2 * idx];
			im += h[j] * xf[2 * idx + 1];
		}
		xd[2 * k] = re; xd[2 * k + 1] = im;
	}
	for (size_t k = k_lo; k < k_hi; k++) {
		// h is symmetric (h[j] == h[ntaps-1-j]), so forward indexing over x matches reverse convolution.
		const float * __restrict__ xp = xf + 2 * ((long)k * ACQ_DEC + c - (ntaps - 1));
		float re = 0, im = 0;
		for (int j = 0; j < ntaps; j++) {
			float hj = h[j];
			re += hj * xp[2 * j];
			im += hj * xp[2 * j + 1];
		}
		xd[2 * k] = re; xd[2 * k + 1] = im;
	}
	for (size_t k = k_hi; k < nd; k++) {
		float re = 0, im = 0;
		for (int j = 0; j < ntaps; j++) {
			long idx = (long)k * ACQ_DEC + c - j;
			if (idx < 0 || idx >= (long)n) continue;
			re += h[j] * xf[2 * idx];
			im += h[j] * xf[2 * idx + 1];
		}
		xd[2 * k] = re; xd[2 * k + 1] = im;
	}
	int nlag = (int)fmin(t_max * a->fs, (double)(nd > (size_t)a->npre ? nd - a->npre : 0));
	if (nlag <= 0) return 0;
	binbest_t *res = calloc((size_t)a->nbins, sizeof(binbest_t));
	pthread_mutex_lock(&a->mu);
	a->cur_nlag = nlag;
	a->cur_ntiles = (nlag + a->T - 1) / a->T;
	a->cur_res = res;
	atomic_store(&a->next, 0);
	a->busy = a->nth;
	a->gen++;
	pthread_cond_broadcast(&a->go);
	pthread_mutex_unlock(&a->mu);
	sgb_acq_run_worker(a, 0);
	pthread_mutex_lock(&a->mu);
	while (a->busy > 0) pthread_cond_wait(&a->done, &a->mu);
	pthread_mutex_unlock(&a->mu);
	sgb_peak_t *pk = malloc(sizeof(sgb_peak_t) * a->nbins);
	for (int b = 0; b < a->nbins; b++) {
		double mean = res[b].cnt ? res[b].sum / res[b].cnt : 1;
		pk[b].z = res[b].p / mean;
		pk[b].t = res[b].lag / a->fs;
		pk[b].f = res[b].f;
	}
	qsort(pk, (size_t)a->nbins, sizeof(sgb_peak_t), by_z);
	int k = 0;
	for (int i = 0; i < a->nbins && k < max; i++) out[k++] = pk[i];
	free(pk); free(res);
	return k;
}

// ---------------- demodulation ----------------

// Integrate chips from an already-mixed cumulative sum cs[0..m] starting at sample s0.
static void chip_int_from_cs(const double complex *cs, long s0, long m, double fs, double t0,
                             int nchips, double off, double complex *out) {
	double a0 = (t0 + off * TC) * fs, step = TC * fs;
	double complex prev = 0;
	for (int k = 0; k <= nchips; k++) {
		double e = a0 + k * step - s0;
		double complex v;
		if (e <= 0) v = 0;
		else if (e >= m) v = cs[m];
		else { long i = (long)e; double fr = e - i; v = cs[i] * (1 - fr) + cs[i + 1] * fr; }
		if (k) out[k - 1] = v - prev;
		prev = v;
	}
}

// Build cumulative sum of x * exp(-j 2pi f t) over [s0, s1).
static double complex *build_mix_cs(const cf_t *x, size_t n, double fs, double f, long s0, long s1,
                                    long *s0_out, long *m_out) {
	if (s0 < 0) s0 = 0;
	if (s1 > (long)n) s1 = (long)n;
	long m = s1 > s0 ? s1 - s0 : 0;
	double complex *cs = malloc(sizeof(double complex) * (size_t)(m + 1));
	cs[0] = 0;
	double complex rot = cexp(-I * 2 * M_PI * f * s0 / fs), stp = cexp(-I * 2 * M_PI * f / fs);
	for (long i = 0; i < m; i++) {
		cs[i + 1] = cs[i] + x[s0 + i] * rot;
		rot *= stp;
	}
	*s0_out = s0;
	*m_out = m;
	return cs;
}

// chip integrals of x*exp(-j2pi f t) over chips starting at t0 + off*Tc, nchips of them
static void chip_int(const cf_t *x, size_t n, double fs, double f, double t0, int nchips, double off,
                     double complex *out) {
	double a0 = (t0 + off * TC) * fs, step = TC * fs;
	long s0 = (long)floor(a0) - 1, s1 = (long)ceil(a0 + nchips * step) + 1;
	long s0c, m;
	double complex *cs = build_mix_cs(x, n, fs, f, s0, s1, &s0c, &m);
	chip_int_from_cs(cs, s0c, m, fs, t0, nchips, off, out);
	free(cs);
}

static double complex pre_sum_bits_cs(const double complex *cs, long s0, long m, double fs, double t0,
                                      const float *ci, const float *cq, double complex *zb,
                                      double complex *a, double complex *b) {
	int npc = SGB_PRE_BITS * SGB_CHIPS_PER_BIT;
	chip_int_from_cs(cs, s0, m, fs, t0, npc, 0.0, a);
	chip_int_from_cs(cs, s0, m, fs, t0, npc, 0.5, b);
	double complex tot = 0;
	for (int k = 0; k < SGB_PRE_BITS; k++) {
		double complex s = 0;
		for (int c = 0; c < SGB_CHIPS_PER_BIT; c++) {
			int i = k * SGB_CHIPS_PER_BIT + c;
			s += a[i] * ci[i] - I * b[i] * cq[i];
		}
		zb[k] = s;
		tot += s;
	}
	return tot;
}

static double complex pre_sum_bits(const cf_t *x, size_t n, double fs, double f, double t0, const float *ci,
                                   const float *cq, double complex *zb) {
	int npc = SGB_PRE_BITS * SGB_CHIPS_PER_BIT;
	double a0 = t0 * fs, step = TC * fs;
	long s0, m;
	double complex *cs = build_mix_cs(x, n, fs, f, (long)floor(a0) - 1, (long)ceil(a0 + (npc + 0.5) * step) + 1, &s0, &m);
	double complex *a = malloc(sizeof(double complex) * npc), *b = malloc(sizeof(double complex) * npc);
	double complex tot = pre_sum_bits_cs(cs, s0, m, fs, t0, ci, cq, zb, a, b);
	free(a); free(b); free(cs);
	return tot;
}

static double complex tw64[64][SGB_PRE_BITS];
static pthread_once_t tw64_once = PTHREAD_ONCE_INIT;
static void tw64_init(void) {
	for (int m = 0; m < 64; m++)
		for (int k = 0; k < SGB_PRE_BITS; k++) tw64[m][k] = cexp(-I * 2 * M_PI * m * k / 64);
}

static double fft64_peak(const double complex *z) {   // max |DFT_64| of 25 values
	pthread_once(&tw64_once, tw64_init);
	double best = 0;
	for (int m = 0; m < 64; m++) {
		double complex s = 0;
		for (int k = 0; k < SGB_PRE_BITS; k++) s += z[k] * tw64[m][k];
		double p = creal(s) * creal(s) + cimag(s) * cimag(s);
		if (p > best) best = p;
	}
	return sqrt(best);
}

static void movavg_nearest(const double *x, int n, int w, double *y) {
	int h = w / 2;
	for (int i = 0; i < n; i++) {
		double s = 0;
		for (int j = i - h; j <= i - h + w - 1; j++) s += x[j < 0 ? 0 : j >= n ? n - 1 : j];
		y[i] = s / w;
	}
}

void sgb_demodulate(const cf_t *x, size_t n, double fs, double t0g, double fg, int mode, sgb_demod_t *d) {
	memset(d, 0, sizeof *d);
	const float *ci = sgb_chips_i(mode), *cq = sgb_chips_q(mode);
	double complex zb[SGB_PRE_BITS];
	double best = -1, t0 = t0g, f = fg;
	int npc = SGB_PRE_BITS * SGB_CHIPS_PER_BIT;
	double complex *pa = malloc(sizeof(double complex) * npc), *pb = malloc(sizeof(double complex) * npc);
	double step = TC * fs;
	long span_s0 = (long)floor((t0g - 1.5 * TC) * fs) - 1;
	long span_s1 = (long)ceil((t0g + (1.5 + npc + 0.5) * TC) * fs) + 1;
	// Mix once per dfh and reuse the cumulative sum across all 13 dtc timing offsets.
	for (double dfh = -20; dfh <= 20.01; dfh += 4) {
		long s0c, mc;
		double complex *cs = build_mix_cs(x, n, fs, fg + dfh, span_s0, span_s1, &s0c, &mc);
		for (double dtc = -1.5; dtc <= 1.501; dtc += 0.25) {
			pre_sum_bits_cs(cs, s0c, mc, fs, t0g + dtc * TC, ci, cq, zb, pa, pb);
			double p = fft64_peak(zb);
			if (p > best) { best = p; t0 = t0g + dtc * TC; f = fg + dfh; }
		}
		free(cs);
	}
	(void)step;
	free(pa); free(pb);
	pre_sum_bits(x, n, fs, f, t0, ci, cq, zb);
	// residual frequency from the phase slope over the preamble bits
	double ph[SGB_PRE_BITS], sx = 0, sy = 0, sxx = 0, sxy = 0;
	for (int k = 0; k < SGB_PRE_BITS; k++) {
		ph[k] = carg(zb[k]);
		if (k) { while (ph[k] - ph[k - 1] > M_PI) ph[k] -= 2 * M_PI; while (ph[k] - ph[k - 1] < -M_PI) ph[k] += 2 * M_PI; }
		sx += k; sy += ph[k]; sxx += (double)k * k; sxy += k * ph[k];
	}
	double slope = (SGB_PRE_BITS * sxy - sx * sy) / (SGB_PRE_BITS * sxx - sx * sx);
	f += slope / (2 * M_PI * SGB_CHIPS_PER_BIT * TC);
	double complex tot = pre_sum_bits(x, n, fs, f, t0, ci, cq, zb);
	for (double dtc = -0.15; dtc <= 0.151; dtc += 0.05) {
		double complex zz[SGB_PRE_BITS];
		double complex tt = pre_sum_bits(x, n, fs, f, t0 + dtc * TC, ci, cq, zz);
		if (cabs(tt) > cabs(tot)) { tot = tt; t0 += dtc * TC; memcpy(zb, zz, sizeof zz); }
	}
	d->t0 = t0;
	// whole burst
	double complex *a = malloc(sizeof(double complex) * SGB_NCHIPS), *b = malloc(sizeof(double complex) * SGB_NCHIPS);
	chip_int(x, n, fs, f, t0, SGB_NCHIPS, 0.0, a);
	chip_int(x, n, fs, f, t0, SGB_NCHIPS, 0.5, b);
	double complex zi[SGB_BITS_PER_CH], zq[SGB_BITS_PER_CH];
	for (int k = 0; k < SGB_BITS_PER_CH; k++) {
		double complex si = 0, sq = 0;
		for (int c = 0; c < SGB_CHIPS_PER_BIT; c++) {
			int i = k * SGB_CHIPS_PER_BIT + c;
			si += a[i] * ci[i];
			sq += -I * b[i] * cq[i];
		}
		zi[k] = si; zq[k] = sq;
	}
	free(a); free(b);
	// frequency residual and drift from the squared bit correlations
	double tb[SGB_BITS_PER_CH], tm = 0;
	for (int k = 0; k < SGB_BITS_PER_CH; k++) { tb[k] = (k + 0.5) * SGB_CHIPS_PER_BIT * TC; tm += tb[k]; }
	tm /= SGB_BITS_PER_CH;
	for (int k = 0; k < SGB_BITS_PER_CH; k++) tb[k] -= tm;
	double complex w[SGB_BITS_PER_CH];
	for (int k = 0; k < SGB_BITS_PER_CH; k++) w[k] = zi[k] * zi[k] + zq[k] * zq[k];
	double bs = -1, bdf = 0, bfd = 0;
	// Factor exp(-2j * 2pi * (df*tb + 0.5*fd*tb^2)) = e_df[k] * e_fd[k] to avoid 740k cexp() calls.
	double complex e_df[61][SGB_BITS_PER_CH];
	int ndf = 0;
	for (double df = -3.0; df <= 3.001; df += 0.1) {
		for (int k = 0; k < SGB_BITS_PER_CH; k++)
			e_df[ndf][k] = cexp(-4 * M_PI * I * df * tb[k]);
		ndf++;
	}
	for (double fd = -10.0; fd <= 10.001; fd += 0.25) {
		double complex wf[SGB_BITS_PER_CH];
		for (int k = 0; k < SGB_BITS_PER_CH; k++)
			wf[k] = w[k] * cexp(-2 * M_PI * I * fd * tb[k] * tb[k]);
		for (int idf = 0; idf < ndf; idf++) {
			double complex s = 0;
			for (int k = 0; k < SGB_BITS_PER_CH; k++) s += wf[k] * e_df[idf][k];
			double p = creal(s) * creal(s) + cimag(s) * cimag(s);
			if (p > bs) { bs = p; bdf = -3.0 + 0.1 * idf; bfd = fd; }
		}
	}
	double theta[SGB_BITS_PER_CH];
	for (int k = 0; k < SGB_BITS_PER_CH; k++) theta[k] = 2 * M_PI * (bdf * tb[k] + 0.5 * bfd * tb[k] * tb[k]);
	double complex p0 = 0;
	for (int k = 0; k < SGB_PRE_BITS; k++) p0 += (zi[k] + zq[k]) * cexp(-I * theta[k]);
	double phi0 = carg(p0), phase[SGB_BITS_PER_CH];
	for (int k = 0; k < SGB_BITS_PER_CH; k++) phase[k] = phi0 + theta[k];
	d->f_hz = f + bdf;
	d->fdot = bfd;
	double re[SGB_BITS_PER_CH], im[SGB_BITS_PER_CH], sre[SGB_BITS_PER_CH], sim[SGB_BITS_PER_CH];
	for (int it = 0; it < 3; it++) {
		double s2e = 0, mue = 0;
		int nme = 2 * (SGB_BITS_PER_CH - SGB_PRE_BITS);
		for (int k = SGB_PRE_BITS; k < SGB_BITS_PER_CH; k++) {
			double complex rot = cexp(-I * phase[k]);
			double complex ai = zi[k] * rot, aq = zq[k] * rot;
			s2e += cimag(ai) * cimag(ai) + cimag(aq) * cimag(aq);
			mue += fabs(creal(ai)) + fabs(creal(aq));
		}
		s2e = fmax(s2e / nme, 1e-12);
		mue /= nme;
		for (int k = 0; k < SGB_BITS_PER_CH; k++) {
			double complex rot = cexp(-I * phase[k]);
			double si = 1.0, sq = 1.0;
			if (k >= SGB_PRE_BITS) {
				double li = fmax(-6.0, fmin(6.0, mue * creal(zi[k] * rot) / s2e));
				double lq = fmax(-6.0, fmin(6.0, mue * creal(zq[k] * rot) / s2e));
				si = tanh(li);
				sq = tanh(lq);
			}
			double complex res = (zi[k] * si + zq[k] * sq) * cexp(-I * (phi0 + theta[k]));
			re[k] = creal(res); im[k] = cimag(res);
		}
		movavg_nearest(re, SGB_BITS_PER_CH, 31, sre);
		movavg_nearest(im, SGB_BITS_PER_CH, 31, sim);
		for (int k = 0; k < SGB_BITS_PER_CH; k++) phase[k] = phi0 + theta[k] + atan2(sim[k], sre[k]);
	}
	double sig2 = 0, mu = 0;
	double ri[SGB_BITS_PER_CH], rq[SGB_BITS_PER_CH];
	for (int k = 0; k < SGB_BITS_PER_CH; k++) {
		double complex rot = cexp(-I * phase[k]);
		double complex a1 = zi[k] * rot, b1 = zq[k] * rot;
		ri[k] = creal(a1); rq[k] = creal(b1);
		if (k >= SGB_PRE_BITS) {
			sig2 += cimag(a1) * cimag(a1) + cimag(b1) * cimag(b1);
			mu += fabs(ri[k]) + fabs(rq[k]);
		}
	}
	int nm = 2 * (SGB_BITS_PER_CH - SGB_PRE_BITS);
	sig2 /= nm;
	mu /= nm;
	for (int k = 0; k < SGB_MSG_BITS / 2; k++) {
		d->llr[2 * k] = -2 * mu * ri[SGB_PRE_BITS + k] / sig2;
		d->llr[2 * k + 1] = -2 * mu * rq[SGB_PRE_BITS + k] / sig2;
	}
	d->ebn0_db = 10 * log10(fmax(mu * mu / (2 * sig2), 1e-6));
	d->pre_z = cabs(tot) / sqrt(sig2 * SGB_PRE_BITS * 2);
	d->ok = 1;
}

static int frame_checks(const uint8_t *bits, char *why, size_t wl) {
	int mid = 0, any = 0;
	for (int i = 30; i < 40; i++) mid = mid << 1 | bits[i];
	for (int i = 0; i < 202; i++) any |= bits[i];
	why[0] = 0;
	if (!any) { snprintf(why, wl, "all-zero frame"); return 0; }
	if (!fgb_mid_valid(mid)) { snprintf(why, wl, "country %d not assigned", mid); return 0; }
	return 1;
}

int sgb_process_block_diag(sgb_acq_t *a, const cf_t *y, size_t n, double f1, double mid, double t_y0,
                           double t_lo, double t_hi, double acq_thr, double prez_thr, sgb_rec_t *out, int max,
                           sgb_subthr_t *sub, int sub_cap, int *nsub, int *npeaks) {
	if (nsub) *nsub = 0;
	if (npeaks) *npeaks = 0;
	int nout = 0;
	double span = sgb_acq_span(a);
	double sub_acq_thr = 0.75 * acq_thr;
	for (double ts = t_lo; ts < t_hi; ts += span) {
		double tmax = fmin(span, t_hi - ts);
		long i0 = lround((ts - t_y0) * f1);
		if (i0 < 0) continue;
		size_t need = (size_t)((tmax + 1.2) * f1);
		if ((size_t)i0 + need > n) need = n - (size_t)i0;
		sgb_peak_t pk[12];
		int np = sgb_acq_search(a, y + i0, need, tmax, pk, 12);
		sgb_demod_t dm[12];
		int nk = 0;
		for (int p = 0; p < np && nk < 12; p++) {
			if (pk[p].z < acq_thr) {
				if (sub && nsub && *nsub < sub_cap && pk[p].z >= sub_acq_thr) {
					double tabs = ts + pk[p].t;
					if (tabs >= t_lo && tabs < t_hi) {
						sgb_subthr_t *s = &sub[(*nsub)++];
						s->t = tabs; s->f_hz = mid + pk[p].f; s->acq_z = pk[p].z;
						s->pre_z = 0; s->ebn0 = -99.0; s->band = NULL; s->stage = "acq_near";
					}
				}
				continue;
			}
			if (npeaks) (*npeaks)++;
			sgb_demodulate(y + i0, need, f1, pk[p].t, pk[p].f, SGB_NORMAL, &dm[nk]);
			if (!dm[nk].ok || dm[nk].pre_z < prez_thr) {
				if (sub && nsub && *nsub < sub_cap && dm[nk].ok) {
					double tabs = ts + dm[nk].t0;
					if (tabs >= t_lo && tabs < t_hi) {
						sgb_subthr_t *s = &sub[(*nsub)++];
						s->t = tabs; s->f_hz = mid + dm[nk].f_hz; s->acq_z = pk[p].z;
						s->pre_z = dm[nk].pre_z; s->ebn0 = dm[nk].ebn0_db; s->band = NULL; s->stage = "pre_near";
					}
				}
				continue;
			}
			// same relay found twice (neighbouring bins)
			int dup = 0;
			for (int q = 0; q < nk; q++)
				if (fabs(dm[q].t0 - dm[nk].t0) < 0.002 && fabs(dm[q].f_hz - dm[nk].f_hz) < 20) dup = 1;
			if (dup) continue;
			nk++;
		}
		char used[12] = {0};
		for (int i = 0; i < nk && nout < max; i++) {
			if (used[i]) continue;
			int grp[8], ng = 0;
			grp[ng++] = i;
			used[i] = 1;
			for (int j = i + 1; j < nk && ng < 8; j++)
				if (!used[j] && fabs(dm[j].t0 - dm[i].t0) < 0.040) { grp[ng++] = j; used[j] = 1; }
			sgb_rec_t *r = &out[nout];
			memset(r, 0, sizeof *r);
			double llr[SGB_MSG_BITS] = {0};
			for (int k = 0; k < ng; k++) {
				sgb_demod_t *q = &dm[grp[k]];
				for (int b = 0; b < SGB_MSG_BITS; b++) llr[b] += q->llr[b];
				uint8_t hb[SGB_MSG_BITS];
				for (int b = 0; b < SGB_MSG_BITS; b++) hb[b] = q->llr[b] > 0;
				r->ralone[k] = sgb_bm_decode(hb) >= 0;
				r->rf[k] = mid + q->f_hz; r->rdt_ms[k] = 1e3 * (q->t0 - dm[i].t0);
				r->reb[k] = q->ebn0_db; r->rpz[k] = q->pre_z;
			}
			r->nrelay = ng;
			r->t = ts + dm[i].t0;
			r->f_hz = mid + dm[i].f_hz;
			if (r->t < t_lo || r->t >= t_hi) continue;   // owned by another block
			for (int b = 0; b < SGB_MSG_BITS; b++) r->bits[b] = llr[b] > 0;
			r->nerr = sgb_bm_decode(r->bits);
			if (r->nerr >= 0) { r->ok = 1; r->hard = 1; }
			else {
				double cost;
				r->flips = sgb_chase(llr, 8, r->bits, &cost);
				r->ok = r->flips >= 0 && r->flips <= 8;
			}
			if (r->ok && !frame_checks(r->bits, r->reasons, sizeof r->reasons)) r->ok = 0;
			r->accept = !r->ok ? 0 : r->hard ? 2 : 1;
			nout++;
		}
	}
	return nout;
}

int sgb_process_block(sgb_acq_t *a, const cf_t *y, size_t n, double f1, double mid, double t_y0,
                      double t_lo, double t_hi, double acq_thr, double prez_thr, sgb_rec_t *out, int max) {
	return sgb_process_block_diag(a, y, n, f1, mid, t_y0, t_lo, t_hi, acq_thr, prez_thr, out, max, NULL, 0, NULL, NULL);
}
