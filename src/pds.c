// SPDX-License-Identifier: GPL-3.0-or-later
// Cospas-Sarsat C/S T.003 (Issue 5 Rev 1) 2400 bps LEOSAR PDS deframer.
#include "pds.h"

#include <math.h>
#include <string.h>

static const double SARP3_SNO_TABLE[8] = {
	32.3, 34.8, 37.5, 41.1, 45.2, 50.1, 55.5, 62.1
};

static inline int popcnt32(uint32_t x) { return __builtin_popcount(x); }
static inline int odd_parity23(uint32_t v23) { return __builtin_parity(v23 & 0x7FFFFFu); }
static inline int odd_parity5(uint32_t v5) { return __builtin_parity(v5 & 0x1Fu); }

void pds_init(pds_deframer_t *d, int chase_L, pds_msg_cb on_msg, void *ctx) {
	memset(d, 0, sizeof *d);
	d->chase_L = chase_L > 0 ? chase_L : 8;
	d->on_msg = on_msg;
	d->cb_ctx = ctx;
}

void pds_reset(pds_deframer_t *d) {
	d->locked = 0;
	d->inverted = 0;
	d->bit_in_block = 0;
	d->good_syncs = 0;
	d->bad_syncs = 0;
	d->sr = 0;
	d->sr_bits = 0;
	d->cand_active = 0;
	d->cand_countdown = 0;
}

static uint32_t extract_word(const double *llrs, int word_idx) {
	uint32_t w = 0;
	int base = word_idx * 24;
	for (int i = 0; i < 24; i++) w = (w << 1) | (llrs[base + i] > 0.0 ? 1u : 0u);
	return w;
}

// Assemble 144 FGB soft LLRs from PDS slot soft LLRs starting at word w_start (2 for SARP-3, 3 for Cospas-2).
static void build_fgb_llrs(const double *slot_llrs, int w_start, int is_long, double out[FGB_BITS]) {
	for (int i = 0; i < 15; i++) out[i] = 10.0;
	for (int i = 0; i < 9; i++) out[15 + i] = FGB_SYNC_NORMAL[i] ? 10.0 : -10.0;
	int nbits = is_long ? 120 : 88;
	int base = w_start * 24;
	for (int i = 0; i < nbits; i++) out[24 + i] = slot_llrs[base + i];
	for (int i = 24 + nbits; i < FGB_BITS; i++) out[i] = -10.0;
}

static int try_sarp3(const double *slot_llrs, const uint32_t w[8], int chase_L, pds_msg_t *m) {
	// Word 0: [23:12] = 0xD60, [11:9]=S/N0, [8]=type, [7]=latest, [6]=RT/PB, [5:0]=level
	uint32_t sync12 = (w[0] >> 12) & 0xFFFu;
	int sync_errs = popcnt32(sync12 ^ PDS_MSG_SYNC);
	if (sync_errs > 2) return 0;

	// Word 2 bit 23 is the FGB format flag (1 = long 144b, 0 = short 112b).
	// If soft bit is uncertain, try the hard decision first, then alternate.
	int fmt_hard = (w[2] >> 23) & 1;
	fgb_frame_t best = {0};
	int chosen_long = fmt_hard;
	for (int attempt = 0; attempt < 2; attempt++) {
		int is_long = attempt == 0 ? fmt_hard : !fmt_hard;
		if (attempt == 1 && fabs(slot_llrs[2 * 24]) > 3.0) break;
		double fgb_llr[FGB_BITS];
		build_fgb_llrs(slot_llrs, 2, is_long, fgb_llr);
		// Force format bit consistency with the hypothesis if we flipped it
		if (attempt == 1) fgb_llr[24] = is_long ? 0.1 : -0.1;
		fgb_frame_t f;
		fgb_decode_soft(fgb_llr, chase_L, &f);
		if (f.ok && f.long_frame == is_long) {
			best = f;
			chosen_long = is_long;
			break;
		}
	}
	if (!best.ok) return 0;
	// Guard against Chase-II hallucinating a codeword across strong mismatched bits
	if (best.bch1_flips > 3 && best.bch1_cost > 10.0) return 0;
	if (best.bch1_flips > 6) return 0;

	// For short messages, Word 7a is nominally 0x000001; sanity-check Word 1 parity if weak sync
	uint32_t w_time = w[1];
	uint32_t w_dop = chosen_long ? w[7] : w[6];
	int time_par_ok = odd_parity23(w_time >> 1) == (int)(w_time & 1u);
	int dop_par_ok = odd_parity23(w_dop >> 1) == (int)(w_dop & 1u);

	// Reject false matches on noisy marginal syncs when BCH-1 required heavy Chase flipping
	if (sync_errs > 1 && !time_par_ok && !dop_par_ok && best.bch1_flips > 2) return 0;
	if (best.bch1_flips >= 4 && (!time_par_ok || !dop_par_ok)) return 0;

	m->kind = SARP_SARSAT_3;
	m->msg_sync_errs = sync_errs;
	m->sno_dbhz = SARP3_SNO_TABLE[(w[0] >> 9) & 7u];
	m->beacon_type = (w[0] >> 8) & 1;
	m->latest = (w[0] >> 7) & 1;
	m->realtime = (w[0] >> 6) & 1;
	m->dru = 0;
	int level = (int)(w[0] & 0x3Fu);
	m->pe_dbm = -140.0 + 0.55 * level;

	uint32_t md = (w_time >> 1) & 0x7FFFFFu;
	m->time_raw = md;
	m->time_par_ok = time_par_ok;
	m->time_rel_s = 0.020 * (double)(md + 1u);   // nominal Fr = 10 MHz -> s = 20 ms
	m->cospas_utc_s = -1.0;

	int32_t dop = (int32_t)((w_dop >> 1) & 0x7FFFFFu);
	if (dop & 0x400000) dop -= 0x800000;         // 23-bit two's complement
	m->dop_raw = dop;
	m->dop_par_ok = dop_par_ok;
	m->f_406_hz = 406050000.0 + (double)dop * 0.015;

	m->fgb = best;
	fgb_hex(best.bits, best.nbits, m->hex);
	m->country = fgb_country(best.bits);
	m->orbitography = fgb_is_orbitography(best.bits);
	return 1;
}

static int try_cospas2(const double *slot_llrs, const uint32_t w[8], int chase_L, pds_msg_t *m) {
	uint32_t sync12 = (w[0] >> 12) & 0xFFFu;
	int sync_errs = popcnt32(sync12 ^ PDS_MSG_SYNC);
	if (sync_errs > 2) return 0;

	// Cospas SARP-2 Word 0 has two 5-bit odd parity fields
	int p0a = odd_parity5((w[0] >> 7) & 0x1Fu) == (int)((w[0] >> 6) & 1u);
	int p0b = odd_parity5((w[0] >> 1) & 0x1Fu) == (int)(w[0] & 1u);

	int fmt_hard = (w[3] >> 23) & 1;
	fgb_frame_t best = {0};
	for (int attempt = 0; attempt < 2; attempt++) {
		int is_long = attempt == 0 ? fmt_hard : !fmt_hard;
		if (attempt == 1 && fabs(slot_llrs[3 * 24]) > 3.0) break;
		double fgb_llr[FGB_BITS];
		build_fgb_llrs(slot_llrs, 3, is_long, fgb_llr);
		if (attempt == 1) fgb_llr[24] = is_long ? 0.1 : -0.1;
		fgb_frame_t f;
		fgb_decode_soft(fgb_llr, chase_L, &f);
		if (f.ok && f.long_frame == is_long) {
			best = f;
			break;
		}
	}
	if (!best.ok) return 0;
	// Guard against Chase-II hallucinating a codeword across strong mismatched bits
	if (best.bch1_flips > 3 && best.bch1_cost > 10.0) return 0;
	if (best.bch1_flips > 6) return 0;

	uint32_t w_dop = w[1];
	uint32_t w_time = w[2];
	int dop_par_ok = odd_parity23(w_dop >> 1) == (int)(w_dop & 1u);
	int time_par_ok = odd_parity23(w_time >> 1) == (int)(w_time & 1u);

	if (!p0a && !p0b && !dop_par_ok && !time_par_ok && best.bch1_flips > 2) return 0;
	if (best.bch1_flips >= 4 && (!time_par_ok || !dop_par_ok)) return 0;

	m->kind = SARP_COSPAS_2;
	m->msg_sync_errs = sync_errs;
	m->sno_dbhz = NAN;
	m->beacon_type = 1;
	m->dru = (int)((w[0] >> 9) & 3u);
	m->latest = (int)((w[0] >> 8) & 1u);
	m->realtime = (int)((w[0] >> 7) & 1u);
	int level = (int)((w[0] >> 1) & 0x1Fu);
	m->pe_dbm = -131.0 + (double)level;   // -161 + L dBW = -131 + L dBm

	uint32_t n_dop = (w_dop >> 1) & 0x7FFFFFu;
	m->dop_raw = (int32_t)n_dop;
	m->dop_par_ok = dop_par_ok;
	double fd = 62500.0 * ((double)n_dop / 4194304.0) - 35000.0;
	m->f_406_hz = 406010000.0 + fd;

	uint32_t tc = (w_time >> 1) & 0x7FFFFFu;
	m->time_raw = tc;
	m->time_par_ok = time_par_ok;
	int hh = (int)((tc >> 18) & 0x1Fu);
	int mm = (int)((tc >> 12) & 0x3Fu);
	int ss = (int)((tc >> 6) & 0x3Fu);
	int t16 = (int)(tc & 0x3Fu);
	double cospas_s = hh * 3600.0 + mm * 60.0 + ss + t16 * 0.016;
	// C/S T.003 §4.1.3: UTC = Cospas time - 2:59:59
	double utc_s = fmod(cospas_s - (2 * 3600 + 59 * 60 + 59) + 86400.0, 86400.0);
	m->cospas_utc_s = utc_s;
	m->time_rel_s = utc_s;

	m->fgb = best;
	fgb_hex(best.bits, best.nbits, m->hex);
	m->country = fgb_country(best.bits);
	m->orbitography = fgb_is_orbitography(best.bits);
	return 1;
}

static void process_slot(pds_deframer_t *d, int slot, int sync_errs) {
	const double *slot_llrs = d->block_llr + (1 + slot * 8) * 24;
	uint32_t w[8];
	int zero_words = 0;
	double sum_abs = 0.0;
	for (int i = 0; i < 8; i++) {
		w[i] = extract_word(slot_llrs, i);
		if (popcnt32(w[i] ^ PDS_ZERO_WORD) <= 2) zero_words++;
	}
	for (int i = 0; i < 192; i++) sum_abs += fabs(slot_llrs[i]);

	// Idle slot: 8 zero words 0x000001
	if (zero_words >= 6) {
		d->slots_idle++;
		return;
	}

	// SARP-3 Housekeeping message (C/S T.003 Fig. 4-14): Word 2 = 0xCE3E00
	if (popcnt32(w[2] ^ 0xCE3E00u) <= 1 && popcnt32(((w[0] >> 12) & 0xFFFu) ^ PDS_MSG_SYNC) > 2) {
		d->slots_hk++;
		return;
	}

	pds_msg_t m3, m2;
	memset(&m3, 0, sizeof m3);
	memset(&m2, 0, sizeof m2);
	m3.slot = m2.slot = slot;
	m3.block_num = m2.block_num = d->block_num;
	m3.sync_errs = m2.sync_errs = sync_errs;
	m3.inverted = m2.inverted = d->inverted;
	m3.mean_bit_llr = m2.mean_bit_llr = sum_abs / 192.0;
	memcpy(m3.words, w, sizeof w);
	memcpy(m2.words, w, sizeof w);

	int ok3 = try_sarp3(slot_llrs, w, d->chase_L, &m3);
	int ok2 = try_cospas2(slot_llrs, w, d->chase_L, &m2);

	int ok = 0;
	pds_msg_t msg;
	if (ok3 && ok2) {
		int p0a = odd_parity5((w[0] >> 7) & 0x1Fu) == (int)((w[0] >> 6) & 1u);
		int p0b = odd_parity5((w[0] >> 1) & 0x1Fu) == (int)(w[0] & 1u);
		int sc3 = 100 - 15 * m3.fgb.bch1_flips - (m3.fgb.long_frame && m3.fgb.pdf2 == 2 ? 12 : 0)
		        + 5 * m3.time_par_ok + 5 * m3.dop_par_ok - 4 * m3.msg_sync_errs;
		int sc2 = 100 - 15 * m2.fgb.bch1_flips - (m2.fgb.long_frame && m2.fgb.pdf2 == 2 ? 12 : 0)
		        + 5 * m2.time_par_ok + 5 * m2.dop_par_ok + 3 * p0a + 3 * p0b - 4 * m2.msg_sync_errs;
		msg = (sc2 > sc3) ? m2 : m3;
		ok = 1;
	} else if (ok3) {
		msg = m3; ok = 1;
	} else if (ok2) {
		msg = m2; ok = 1;
	}

	if (ok) {
		d->slots_msg_ok++;
		if (d->on_msg) d->on_msg(&msg, d->cb_ctx);
	} else {
		d->slots_msg_fail++;
	}
}

static void process_block(pds_deframer_t *d) {
	uint32_t w0 = extract_word(d->block_llr, 0);
	int errs = popcnt32(w0 ^ PDS_FRAME_SYNC);
	d->last_sync_errs = errs;
	if (errs <= 4) {
		d->good_syncs++;
		d->bad_syncs = 0;
		d->blocks_ok++;
		d->block_num++;
		for (int s = 0; s < 3; s++) process_slot(d, s, errs);
	} else {
		d->bad_syncs++;
		// Flywheel for up to 3 blocks in deep fades, still attempting slots on first miss
		if (d->bad_syncs == 1) {
			d->block_num++;
			for (int s = 0; s < 3; s++) process_slot(d, s, errs);
		}
		if (d->bad_syncs >= 4) {
			pds_reset(d);
		}
	}
}

void pds_push_bit(pds_deframer_t *d, double llr) {
	d->total_bits++;
	uint32_t bit = llr > 0.0 ? 1u : 0u;
	d->sr = ((d->sr << 1) | bit) & 0xFFFFFFu;
	if (d->sr_bits < 24) d->sr_bits++;

	if (d->locked) {
		d->block_llr[d->bit_in_block++] = d->inverted ? -llr : llr;
		if (d->bit_in_block == PDS_BITS) {
			process_block(d);
			d->bit_in_block = 0;
		}
		return;
	}

	// Unlocked acquisition: look for 0x42BB1F (or inverted 0xBD44E0) repeating exactly 600 bits later
	if (d->cand_active) {
		double s_llr = d->cand_inv ? -llr : llr;
		if (d->bit_in_block < PDS_BITS) {
			d->block_llr[d->bit_in_block++] = s_llr;
		} else {
			int si = 24 - d->cand_countdown;
			if (si >= 0 && si < 24) d->next_sync_llr[si] = s_llr;
		}
		d->cand_countdown--;
		if (d->cand_countdown == 0) {
			uint32_t target = d->cand_inv ? (PDS_FRAME_SYNC ^ 0xFFFFFFu) : PDS_FRAME_SYNC;
			int errs = popcnt32(d->sr ^ target);
			if (errs <= 3) {
				// Confirmed lock! Process the block we buffered during the 600-bit wait,
				// then start the next block with the 24 sync bits we just received.
				d->locked = 1;
				d->inverted = d->cand_inv;
				d->good_syncs = 2;
				d->bad_syncs = 0;
				d->cand_active = 0;
				process_block(d);
				memcpy(d->block_llr, d->next_sync_llr, sizeof d->next_sync_llr);
				d->bit_in_block = 24;
				return;
			}
			d->cand_active = 0;
			d->bit_in_block = 0;
		}
	}

	if (!d->cand_active && d->sr_bits >= 24) {
		int e_norm = popcnt32(d->sr ^ PDS_FRAME_SYNC);
		int e_inv = popcnt32(d->sr ^ (PDS_FRAME_SYNC ^ 0xFFFFFFu));
		if (e_norm <= 2 || e_inv <= 2) {
			d->cand_active = 1;
			d->cand_inv = (e_inv < e_norm);
			d->cand_countdown = PDS_BITS;
			for (int i = 0; i < 24; i++) {
				int b = (d->sr >> (23 - i)) & 1u;
				if (d->cand_inv) b ^= 1;
				d->block_llr[i] = b ? 5.0 : -5.0;
			}
			d->bit_in_block = 24;
		}
	}
}

// ---- Synthetic encoders for unit testing ----

static uint32_t pack_bits(const uint8_t *bits, int offset, int n) {
	uint32_t v = 0;
	for (int i = 0; i < n; i++) v = (v << 1) | (bits[offset + i] & 1u);
	return v;
}

void pds_encode_sarp3_slot(const uint8_t *fgb_bits, int long_frame, int realtime, int latest,
                           int sno_code, int level, uint32_t time_md, int32_t dop_signed,
                           uint32_t out_words[8]) {
	out_words[0] = (PDS_MSG_SYNC << 12) | (((uint32_t)sno_code & 7u) << 9) | (1u << 8) |
	               (((uint32_t)latest & 1u) << 7) | (((uint32_t)realtime & 1u) << 6) |
	               ((uint32_t)level & 0x3Fu);
	uint32_t md = time_md & 0x7FFFFFu;
	out_words[1] = (md << 1) | (uint32_t)odd_parity23(md);
	out_words[2] = pack_bits(fgb_bits, 24, 24);
	out_words[3] = pack_bits(fgb_bits, 48, 24);
	out_words[4] = pack_bits(fgb_bits, 72, 24);
	uint32_t d23 = (uint32_t)dop_signed & 0x7FFFFFu;
	uint32_t w_dop = (d23 << 1) | (uint32_t)odd_parity23(d23);
	if (long_frame) {
		out_words[5] = pack_bits(fgb_bits, 96, 24);
		out_words[6] = pack_bits(fgb_bits, 120, 24);
		out_words[7] = w_dop;
	} else {
		out_words[5] = pack_bits(fgb_bits, 96, 16) << 8;
		out_words[6] = w_dop;
		out_words[7] = PDS_ZERO_WORD;
	}
}

void pds_encode_cospas2_slot(const uint8_t *fgb_bits, int long_frame, int realtime, int latest,
                             int dru, int level, double utc_sec_of_day, double f_406_hz,
                             uint32_t out_words[8]) {
	uint32_t top5 = (((uint32_t)dru & 3u) << 2) | (((uint32_t)latest & 1u) << 1) | ((uint32_t)realtime & 1u);
	uint32_t lv5 = (uint32_t)level & 0x1Fu;
	out_words[0] = (PDS_MSG_SYNC << 12) | (top5 << 7) | ((uint32_t)odd_parity5(top5) << 6) |
	               (lv5 << 1) | (uint32_t)odd_parity5(lv5);
	double fd = f_406_hz - 406010000.0;
	uint32_t n_dop = (uint32_t)llround((fd + 35000.0) * 4194304.0 / 62500.0) & 0x7FFFFFu;
	out_words[1] = (n_dop << 1) | (uint32_t)odd_parity23(n_dop);
	double cs = fmod(utc_sec_of_day + (2 * 3600 + 59 * 60 + 59), 86400.0);
	int hh = (int)(cs / 3600.0);
	int mm = (int)(fmod(cs, 3600.0) / 60.0);
	int ss = (int)fmod(cs, 60.0);
	int t16 = (int)llround((cs - floor(cs)) / 0.016);
	if (t16 > 62) t16 = 62;
	uint32_t tc = (((uint32_t)hh & 0x1Fu) << 18) | (((uint32_t)mm & 0x3Fu) << 12) |
	              (((uint32_t)ss & 0x3Fu) << 6) | ((uint32_t)t16 & 0x3Fu);
	out_words[2] = (tc << 1) | (uint32_t)odd_parity23(tc);
	out_words[3] = pack_bits(fgb_bits, 24, 24);
	out_words[4] = pack_bits(fgb_bits, 48, 24);
	out_words[5] = pack_bits(fgb_bits, 72, 24);
	if (long_frame) {
		out_words[6] = pack_bits(fgb_bits, 96, 24);
		out_words[7] = pack_bits(fgb_bits, 120, 24);
	} else {
		out_words[6] = pack_bits(fgb_bits, 96, 16) << 8;
		out_words[7] = PDS_ZERO_WORD;
	}
}
