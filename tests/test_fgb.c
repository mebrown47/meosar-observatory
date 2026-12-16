// SPDX-License-Identifier: GPL-3.0-or-later
// Codec checks: dec406's FGB test vector, Chase gain on noisy frames.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dsp.h"
#include "fgb.h"

static double gauss(void) {
	double u = (rand() + 1.0) / (RAND_MAX + 2.0), v = (rand() + 1.0) / (RAND_MAX + 2.0);
	return sqrt(-2 * log(u)) * cos(2 * M_PI * v);
}

int main(void) {
	fgb_init();
	int fails = 0;
	const char *h = "8E3301E2402B002BBA863609670908";
	uint8_t bits[FGB_BITS];
	int n = fgb_build(h, bits);
	char out[40];
	fgb_hex(bits, n, out);
	printf("rebuild %s -> %s %s\n", h, out, strcmp(h, out) ? "FAIL" : "ok");
	fails += strcmp(h, out) != 0;
	// Bounds check: out-of-range L values must clamp safely without stack overflow or UB.
	{
		double clean[FGB_BITS];
		for (int i = 0; i < FGB_BITS; i++) clean[i] = bits[i] ? 5.0 : -5.0;
		fgb_frame_t f;
		fgb_decode_soft(clean, -1, &f);
		if (!f.ok || memcmp(f.bits + 24, bits + 24, 82)) { printf("L=-1 clamp FAIL\n"); fails++; }
		fgb_decode_soft(clean, 20, &f);
		if (!f.ok || memcmp(f.bits + 24, bits + 24, 82)) { printf("L=20 clamp FAIL\n"); fails++; }
		printf("L clamp (-1, 20): %s\n", fails ? "FAIL" : "ok");
	}
	// Channeliser rotating-phasor check: pure tone at f_hz with non-zero n0 mixes to DC (+1+0j)
	// across multiple 1024-sample renormalisation boundaries.
	{
		const size_t ns = 6000;
		const double fs = 125000.0, f_hz = 17321.5;
		const long long n0 = 1234567;
		const int D = 6;
		cf_t *in = malloc(sizeof(cf_t) * ns);
		cf_t *y = malloc(sizeof(cf_t) * ((ns + D - 1) / D));
		for (size_t i = 0; i < ns; i++) {
			double ph = 2 * M_PI * f_hz * (double)((long long)i + n0) / fs;
			in[i] = (float)cos(ph) + (float)sin(ph) * I;
		}
		size_t nout = channelise(in, ns, f_hz, fs, D, 8000.0, n0, y);
		double max_err = 0.0;
		for (size_t k = 16; k + 16 < nout; k++) {
			double err = hypot(crealf(y[k]) - 1.0, cimagf(y[k]));
			if (err > max_err) max_err = err;
		}
		int ch_ok = nout == (ns + D - 1) / D && max_err < 1e-5;
		printf("channelise phasor max_err %.2e: %s\n", max_err, ch_ok ? "ok" : "FAIL");
		fails += !ch_ok;
		free(in); free(y);
	}
	srand(7);
	for (int eb = 1; eb <= 4; eb++) {
		double sig = sqrt(1 / (2 * pow(10, eb / 10.0)));
		int ok_h = 0, ok_c = 0, N = 300;
		for (int t = 0; t < N; t++) {
			double llr[FGB_BITS];
			for (int i = 0; i < FGB_BITS; i++) llr[i] = 2 * ((bits[i] ? 1 : -1) + sig * gauss()) / (sig * sig);
			fgb_frame_t f;
			fgb_decode_soft(llr, 0, &f);
			ok_h += f.nbits && !memcmp(f.bits + 24, bits + 24, 82);
			fgb_decode_soft(llr, 10, &f);
			ok_c += f.nbits && !memcmp(f.bits + 24, bits + 24, 82);
		}
		printf("Eb/N0 %d dB: BCH-1 hard %5.1f%%  Chase L=10 %5.1f%%\n", eb, 100.0 * ok_h / N, 100.0 * ok_c / N);
		if (eb == 3 && ok_c < N * 0.97) fails++;
	}
	printf("%s\n", fails ? "FAILED" : "all ok");
	return fails != 0;
}
