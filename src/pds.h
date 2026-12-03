// SPDX-License-Identifier: GPL-3.0-or-later
// Cospas-Sarsat C/S T.003 (Issue 5 Rev 1) 2400 bps LEOSAR Processed Data Stream (PDS) deframer.
// Supports Sarsat SARP-3 (MetOp-B/C) and Cospas SARP-2 (Meteor-M2) 25-word (600-bit) blocks.
#ifndef LEOSAR_PDS_H
#define LEOSAR_PDS_H

#include "fgb.h"
#include <stdint.h>

#define PDS_FRAME_SYNC 0x42BB1Fu
#define PDS_ZERO_WORD  0x000001u
#define PDS_MSG_SYNC   0xD60u
#define PDS_WORDS      25
#define PDS_BITS       (PDS_WORDS * 24)   // 600 bits = 0.25 s at 2400 bps

typedef enum {
	SARP_UNKNOWN = 0,
	SARP_SARSAT_3 = 1,   // MetOp-B, MetOp-C
	SARP_COSPAS_2 = 2,   // Meteor-M2-2/3/4
} sarp_kind_t;

typedef struct {
	sarp_kind_t kind;
	int slot;              // 0, 1, or 2 inside the 25-word PDS block
	int block_num;         // monotonic locked block index
	int sync_errs;         // bit errors on the 0x42BB1F block sync word
	int inverted;          // 1 if locked on inverted 0xBD44E0 polarity
	int msg_sync_errs;     // bit errors on 0xD60 message header

	// SARP metadata
	int realtime;          // 1 = real-time local mode (~15s delay), 0 = global memory playback
	int latest;            // 1 = most recent stored playback message
	int beacon_type;       // SARP-3: 1 = C/S T.001 beacon, 0 = new type
	int dru;               // Cospas SARP-2: DRU 1..3 (0 for SARP-3)
	double sno_dbhz;       // SARP-3 S/N0 step (dB-Hz), NAN if not SARP-3
	double pe_dbm;         // onboard received beacon power (dBm)

	// Onboard time and Doppler measurements
	uint32_t time_raw;     // 23-bit raw time counter (SARP-3) or packed HH:MM:SS:16ms (Cospas)
	int time_par_ok;       // odd parity check on Word 1 (SARP-3) / Word 2 (Cospas)
	double time_rel_s;     // SARP-3 relative time s*(Md+1) in seconds (mod ~46.6h)
	double cospas_utc_s;   // Cospas SARP-2 absolute UTC seconds of day [0, 86400), -1 if N/A

	int32_t dop_raw;       // 23-bit signed (SARP-3) or unsigned (Cospas) Doppler word
	int dop_par_ok;        // odd parity check on Doppler word
	double f_406_hz;       // spacecraft input 406 MHz frequency (Hz, nominal USO)

	// Decoded 406 MHz FGB beacon frame (BCH-1 / BCH-2 soft-decoded)
	fgb_frame_t fgb;
	char hex[32];
	int country;
	int orbitography;
	double mean_bit_llr;   // average |LLR| across this 192-bit slot (downlink quality)

	// Raw 8 x 24-bit words for diagnostics / audit
	uint32_t words[8];
} pds_msg_t;

typedef void (*pds_msg_cb)(const pds_msg_t *msg, void *ctx);

typedef struct {
	int chase_L;
	pds_msg_cb on_msg;
	void *cb_ctx;

	// Sync state machine
	int locked;
	int inverted;
	int bit_in_block;
	int good_syncs;
	int bad_syncs;
	int block_num;

	// Sliding 24-bit shift register for acquisition
	uint32_t sr;
	int sr_bits;
	// Pending verification: saw sync candidate, wait 600 bits to confirm second sync
	int cand_active;
	int cand_inv;
	int cand_countdown;

	// Current 600-bit block soft LLRs + 24-bit staging for candidate verification
	double block_llr[PDS_BITS];
	double next_sync_llr[24];

	// Statistics
	long long total_bits;
	long long blocks_ok;
	long long slots_idle;
	long long slots_hk;
	long long slots_msg_ok;
	long long slots_msg_fail;
	int last_sync_errs;
} pds_deframer_t;

void pds_init(pds_deframer_t *d, int chase_L, pds_msg_cb on_msg, void *ctx);
void pds_reset(pds_deframer_t *d);
void pds_push_bit(pds_deframer_t *d, double llr);

// Helper: encode a synthetic SARP-3 or Cospas SARP-2 8-word slot for unit tests.
void pds_encode_sarp3_slot(const uint8_t *fgb_bits, int long_frame, int realtime, int latest,
                           int sno_code, int level, uint32_t time_md, int32_t dop_signed,
                           uint32_t out_words[8]);
void pds_encode_cospas2_slot(const uint8_t *fgb_bits, int long_frame, int realtime, int latest,
                             int dru, int level, double utc_sec_of_day, double f_406_hz,
                             uint32_t out_words[8]);

#endif
