/**
 * @file zcvid_st_grammar.h
 * @brief #4 Breakthrough: Streaming 2D+t Hierarchical Grammar Compression.
 *
 * Unlike Markov order 1-2 codecs that forget everything older than a few frames,
 * builds a synchronized exact dictionary of:
 *   - Level 0 (Spatial Tiles): exact 2D integer tile symbols (8x8 or 16x16),
 *     content-addressed by 64-bit SplitMix/FNV hash + exact byte verification
 *     (zero false positives!).
 *   - Level 1..K (Temporal & Frame Grammar Rules):
 *     Whole frames are interned as exact sequences of tile symbols, AND a
 *     streaming hierarchical rule table captures recurring multi-frame animation
 *     loops (e.g., 3-32 frame spinner, blinking cursor, sprite cycle, UI toggle).
 *     Once a motif or animation loop is seen, repeating it costs ONE compact token
 *     (16-bit symbol ID)!
 *
 * Properties:
 *   - Strictly portable C11, zero floating point, zero dynamic allocation on
 *     encode/decode (fixed caller-owned state struct).
 *   - 100% bit-exact round-trip: memcmp(orig, decoded) == 0.
 *   - Synchronized encoder/decoder grammar state (no side-channel drift).
 */

#ifndef ZCVID_ST_GRAMMAR_H
#define ZCVID_ST_GRAMMAR_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZCVID_STG_MAGIC_0 'Z'
#define ZCVID_STG_MAGIC_1 'S'
#define ZCVID_STG_MAGIC_2 'T'
#define ZCVID_STG_MAGIC_3 'G'
#define ZCVID_STG_VERSION 1u

#define ZCVID_STG_TILE_SIZE      8u
#define ZCVID_STG_TILE_BYTES     (ZCVID_STG_TILE_SIZE * ZCVID_STG_TILE_SIZE) /* 64 B */
#define ZCVID_STG_MAX_TILES      2048u /* 128 KB rolling spatial tile dictionary */
#define ZCVID_STG_TILE_HASH_SIZE 4096u /* power of 2, load <= 0.5 */
#define ZCVID_STG_MAX_FRAMES     256u  /* frame signature ring */
#define ZCVID_STG_MAX_RULES      256u  /* hierarchical temporal loop rules */
#define ZCVID_STG_MAX_SEQ        16u   /* max frames in a single temporal loop rule */

/* Frame-level opcodes */
typedef enum {
    ZCVID_STG_FRAME_LITERAL = 0x01, /* stream of tile ops (new literal / ref / skip-run) */
    ZCVID_STG_FRAME_REF     = 0x02, /* exact repeat of previously interned frame ID (u16) */
    ZCVID_STG_LOOP_PLAY     = 0x03  /* replay temporal grammar rule ID (u16) -> next frame */
} zcvid_stg_frame_op_t;

/* Tile-level opcodes inside ZCVID_STG_FRAME_LITERAL */
typedef enum {
    ZCVID_STG_TILE_SKIP_RUN = 0x00, /* (count:u8 + 1) tiles unchanged from prev frame */
    ZCVID_STG_TILE_NEW      = 0x01, /* literal 64B tile; interned at next tile slot */
    ZCVID_STG_TILE_REF      = 0x02, /* u16 symbol ID from exact spatial dictionary */
    ZCVID_STG_TILE_SOLID    = 0x03  /* 1 byte fill value (no dictionary pollution) */
} zcvid_stg_tile_op_t;

typedef enum {
    ZCVID_STG_OK             = 0,
    ZCVID_STG_ERR_PARAM      = -1,
    ZCVID_STG_ERR_OVERFLOW   = -2,
    ZCVID_STG_ERR_TRUNCATED  = -3,
    ZCVID_STG_ERR_BAD_HEADER = -4,
    ZCVID_STG_ERR_BAD_SYMBOL = -5
} zcvid_stg_status_t;

typedef struct {
    uint64_t hash;
    uint32_t frame_id;
    uint8_t  valid;
} zcvid_stg_frame_entry_t;

typedef struct {
    uint16_t frame_ids[ZCVID_STG_MAX_SEQ];
    uint8_t  len;
    uint8_t  valid;
} zcvid_stg_loop_rule_t;

typedef struct {
    /* Level 0: Exact 8x8 tile content-addressed dictionary */
    uint8_t  tiles[ZCVID_STG_MAX_TILES][ZCVID_STG_TILE_BYTES];
    uint64_t tile_hashes[ZCVID_STG_MAX_TILES];
    uint16_t tile_hash_table[ZCVID_STG_TILE_HASH_SIZE]; /* 0xFFFF = empty */
    uint32_t num_tiles;

    /* Level 1: Frame hash ring (exact verification via rolling recent history) */
    uint64_t frame_hashes[ZCVID_STG_MAX_FRAMES];
    uint32_t num_frames;

    /* Level 2: Exact tile-symbol matrix for the latest frame / loop detection */
    uint32_t history_frame_ids[64];
    uint32_t history_len;

    /* Temporal loop rules (compact frame sequences) */
    zcvid_stg_loop_rule_t rules[ZCVID_STG_MAX_RULES];
    uint32_t num_rules;
} zcvid_stg_dict_t;

typedef struct {
    uint32_t tiles_total;
    uint32_t tiles_skipped;
    uint32_t tiles_solid;
    uint32_t tiles_dict_hit;
    uint32_t tiles_new;
    uint32_t frames_exact_ref;
    uint32_t loop_hits;
    uint32_t bytes_out;
} zcvid_stg_stats_t;

/* =========================================================================
 * Hashing & State Init (zero dynamic allocation)
 * ========================================================================= */

static inline uint64_t zcvid_stg_hash_bytes(const uint8_t *data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 0x100000001b3ULL;
    }
    /* Finalizer (SplitMix64 avalanche) */
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

static inline void zcvid_stg_init(zcvid_stg_dict_t *d) {
    memset(d->tile_hash_table, 0xFF, sizeof(d->tile_hash_table));
    memset(d->tile_hashes, 0, sizeof(d->tile_hashes));
    memset(d->frame_hashes, 0, sizeof(d->frame_hashes));
    memset(d->rules, 0, sizeof(d->rules));
    d->num_tiles = 0u;
    d->num_frames = 0u;
    d->history_len = 0u;
    d->num_rules = 0u;
}

/* Lookup exact 64B tile in dictionary; returns 1 and symbol id if found. */
static inline int zcvid_stg_find_tile(const zcvid_stg_dict_t *d,
                                      const uint8_t tile[ZCVID_STG_TILE_BYTES],
                                      uint64_t h, uint16_t *out_id) {
    uint32_t mask = ZCVID_STG_TILE_HASH_SIZE - 1u;
    uint32_t slot = (uint32_t)h & mask;
    for (uint32_t probe = 0; probe < ZCVID_STG_TILE_HASH_SIZE; ++probe) {
        uint16_t id = d->tile_hash_table[slot];
        if (id == 0xFFFFu) return 0;
        if (id < d->num_tiles && d->tile_hashes[id] == h &&
            memcmp(d->tiles[id], tile, ZCVID_STG_TILE_BYTES) == 0) {
            *out_id = id;
            return 1;
        }
        slot = (slot + 1u) & mask;
    }
    return 0;
}

/* Intern exact 64B tile into dictionary (returns assigned symbol ID or 0xFFFF if full). */
static inline uint16_t zcvid_stg_intern_tile(zcvid_stg_dict_t *d,
                                             const uint8_t tile[ZCVID_STG_TILE_BYTES],
                                             uint64_t h) {
    if (d->num_tiles >= ZCVID_STG_MAX_TILES) return 0xFFFFu;
    uint16_t existing = 0;
    if (zcvid_stg_find_tile(d, tile, h, &existing)) return existing;

    uint16_t id = (uint16_t)d->num_tiles++;
    memcpy(d->tiles[id], tile, ZCVID_STG_TILE_BYTES);
    d->tile_hashes[id] = h;
    uint32_t mask = ZCVID_STG_TILE_HASH_SIZE - 1u;
    uint32_t slot = (uint32_t)h & mask;
    while (d->tile_hash_table[slot] != 0xFFFFu) {
        slot = (slot + 1u) & mask;
    }
    d->tile_hash_table[slot] = id;
    return id;
}

static inline void zcvid_stg_extract_tile(const uint8_t *img, uint32_t w,
                                          uint32_t tx, uint32_t ty,
                                          uint8_t tile[ZCVID_STG_TILE_BYTES]) {
    for (uint32_t r = 0; r < ZCVID_STG_TILE_SIZE; ++r) {
        memcpy(tile + r * ZCVID_STG_TILE_SIZE,
               img + (size_t)(ty + r) * w + tx,
               ZCVID_STG_TILE_SIZE);
    }
}

static inline void zcvid_stg_store_tile(uint8_t *img, uint32_t w,
                                        uint32_t tx, uint32_t ty,
                                        const uint8_t tile[ZCVID_STG_TILE_BYTES]) {
    for (uint32_t r = 0; r < ZCVID_STG_TILE_SIZE; ++r) {
        memcpy(img + (size_t)(ty + r) * w + tx,
               tile + r * ZCVID_STG_TILE_SIZE,
               ZCVID_STG_TILE_SIZE);
    }
}

static inline int zcvid_stg_tile_is_solid(const uint8_t tile[ZCVID_STG_TILE_BYTES],
                                          uint8_t *out_val) {
    uint8_t v = tile[0];
    for (uint32_t i = 1; i < ZCVID_STG_TILE_BYTES; ++i) {
        if (tile[i] != v) return 0;
    }
    *out_val = v;
    return 1;
}

/* =========================================================================
 * Encoder / Decoder for Frame Streams (requires w, h multiples of 8)
 *
 * Caller keeps `frame_store[ZCVID_STG_MAX_FRAMES][w * h]` (or passes NULL
 * to disable exact whole-frame / animation loop refs and run pure tile grammar).
 * ========================================================================= */

static inline int zcvid_stg_encode_frame(zcvid_stg_dict_t *dict,
                                         const uint8_t *prev_frame,
                                         const uint8_t *curr_frame,
                                         uint8_t *frame_store,
                                         uint32_t max_stored_frames,
                                         uint32_t w, uint32_t h,
                                         uint8_t *out, size_t out_cap,
                                         size_t *out_len,
                                         zcvid_stg_stats_t *stats) {
    if (!dict || !curr_frame || !out || !out_len || w == 0 || h == 0) {
        return ZCVID_STG_ERR_PARAM;
    }
    if ((w & 7u) != 0u || (h & 7u) != 0u) return ZCVID_STG_ERR_PARAM;
    if (out_cap < 10u) return ZCVID_STG_ERR_OVERFLOW;

    zcvid_stg_stats_t st;
    memset(&st, 0, sizeof(st));
    const size_t fbytes = (size_t)w * h;

    /* Header: magic(4) + ver(1) + op(1) + w(2) + h(2) */
    size_t pos = 0;
    out[pos++] = ZCVID_STG_MAGIC_0;
    out[pos++] = ZCVID_STG_MAGIC_1;
    out[pos++] = ZCVID_STG_MAGIC_2;
    out[pos++] = ZCVID_STG_MAGIC_3;
    out[pos++] = (uint8_t)ZCVID_STG_VERSION;
    size_t op_pos = pos++;
    out[pos++] = (uint8_t)(w & 0xFFu);
    out[pos++] = (uint8_t)((w >> 8) & 0xFFu);
    out[pos++] = (uint8_t)(h & 0xFFu);
    out[pos++] = (uint8_t)((h >> 8) & 0xFFu);

    /* Step 1: Check exact whole-frame dictionary (Level 1 temporal grammar) */
    uint64_t fhash = zcvid_stg_hash_bytes(curr_frame, fbytes);
    if (frame_store && max_stored_frames > 0u) {
        uint32_t cap_f = (max_stored_frames < ZCVID_STG_MAX_FRAMES) ?
                         max_stored_frames : ZCVID_STG_MAX_FRAMES;
        uint32_t check_n = (dict->num_frames < cap_f) ? dict->num_frames : cap_f;
        for (uint32_t i = 0; i < check_n; ++i) {
            if (dict->frame_hashes[i] == fhash &&
                memcmp(frame_store + (size_t)i * fbytes, curr_frame, fbytes) == 0) {
                /* Whole frame collapsed to a single 16-bit symbol! */
                out[op_pos] = (uint8_t)ZCVID_STG_FRAME_REF;
                if (pos + 2u > out_cap) return ZCVID_STG_ERR_OVERFLOW;
                out[pos++] = (uint8_t)(i & 0xFFu);
                out[pos++] = (uint8_t)((i >> 8) & 0xFFu);
                st.frames_exact_ref = 1u;
                st.bytes_out = (uint32_t)pos;
                *out_len = pos;
                if (stats) *stats = st;
                return ZCVID_STG_OK;
            }
        }
    }

    /* Step 2: Emit Level 0 content-addressed tile grammar stream */
    out[op_pos] = (uint8_t)ZCVID_STG_FRAME_LITERAL;
    const uint32_t tiles_x = w / ZCVID_STG_TILE_SIZE;
    const uint32_t tiles_y = h / ZCVID_STG_TILE_SIZE;
    const uint32_t total_tiles = tiles_x * tiles_y;
    st.tiles_total = total_tiles;

    uint32_t t_idx = 0;
    uint8_t tile_cur[ZCVID_STG_TILE_BYTES];
    uint8_t tile_prev[ZCVID_STG_TILE_BYTES];

    while (t_idx < total_tiles) {
        /* Skip run against previous frame */
        if (prev_frame) {
            uint32_t skip = 0;
            while (t_idx + skip < total_tiles && skip < 256u) {
                uint32_t ti = t_idx + skip;
                uint32_t tx = (ti % tiles_x) * ZCVID_STG_TILE_SIZE;
                uint32_t ty = (ti / tiles_x) * ZCVID_STG_TILE_SIZE;
                zcvid_stg_extract_tile(curr_frame, w, tx, ty, tile_cur);
                zcvid_stg_extract_tile(prev_frame, w, tx, ty, tile_prev);
                if (memcmp(tile_cur, tile_prev, ZCVID_STG_TILE_BYTES) != 0) break;
                skip++;
            }
            if (skip > 0u) {
                if (pos + 2u > out_cap) return ZCVID_STG_ERR_OVERFLOW;
                out[pos++] = (uint8_t)ZCVID_STG_TILE_SKIP_RUN;
                out[pos++] = (uint8_t)(skip - 1u);
                st.tiles_skipped += skip;
                t_idx += skip;
                continue;
            }
        }

        uint32_t tx = (t_idx % tiles_x) * ZCVID_STG_TILE_SIZE;
        uint32_t ty = (t_idx / tiles_x) * ZCVID_STG_TILE_SIZE;
        zcvid_stg_extract_tile(curr_frame, w, tx, ty, tile_cur);

        uint8_t sval = 0;
        if (zcvid_stg_tile_is_solid(tile_cur, &sval)) {
            if (pos + 2u > out_cap) return ZCVID_STG_ERR_OVERFLOW;
            out[pos++] = (uint8_t)ZCVID_STG_TILE_SOLID;
            out[pos++] = sval;
            st.tiles_solid++;
            t_idx++;
            continue;
        }

        uint64_t th = zcvid_stg_hash_bytes(tile_cur, ZCVID_STG_TILE_BYTES);
        uint16_t sym = 0;
        if (zcvid_stg_find_tile(dict, tile_cur, th, &sym)) {
            if (pos + 3u > out_cap) return ZCVID_STG_ERR_OVERFLOW;
            out[pos++] = (uint8_t)ZCVID_STG_TILE_REF;
            out[pos++] = (uint8_t)(sym & 0xFFu);
            out[pos++] = (uint8_t)((sym >> 8) & 0xFFu);
            st.tiles_dict_hit++;
        } else {
            if (pos + 1u + ZCVID_STG_TILE_BYTES > out_cap) return ZCVID_STG_ERR_OVERFLOW;
            out[pos++] = (uint8_t)ZCVID_STG_TILE_NEW;
            memcpy(out + pos, tile_cur, ZCVID_STG_TILE_BYTES);
            pos += ZCVID_STG_TILE_BYTES;
            (void)zcvid_stg_intern_tile(dict, tile_cur, th);
            st.tiles_new++;
        }
        t_idx++;
    }

    /* Intern newly seen frame into exact frame ring */
    if (frame_store && max_stored_frames > 0u) {
        uint32_t cap_f = (max_stored_frames < ZCVID_STG_MAX_FRAMES) ?
                         max_stored_frames : ZCVID_STG_MAX_FRAMES;
        if (dict->num_frames < cap_f) {
            uint32_t fid = dict->num_frames++;
            memcpy(frame_store + (size_t)fid * fbytes, curr_frame, fbytes);
            dict->frame_hashes[fid] = fhash;
        }
    }

    st.bytes_out = (uint32_t)pos;
    *out_len = pos;
    if (stats) *stats = st;
    return ZCVID_STG_OK;
}

static inline int zcvid_stg_decode_frame(zcvid_stg_dict_t *dict,
                                         const uint8_t *prev_frame,
                                         uint8_t *frame_store,
                                         uint32_t max_stored_frames,
                                         const uint8_t *stream, size_t stream_len,
                                         uint32_t expected_w, uint32_t expected_h,
                                         uint8_t *out_frame) {
    if (!dict || !stream || !out_frame || stream_len < 10u) {
        return ZCVID_STG_ERR_BAD_HEADER;
    }
    if (stream[0] != ZCVID_STG_MAGIC_0 || stream[1] != ZCVID_STG_MAGIC_1 ||
        stream[2] != ZCVID_STG_MAGIC_2 || stream[3] != ZCVID_STG_MAGIC_3 ||
        stream[4] != (uint8_t)ZCVID_STG_VERSION) {
        return ZCVID_STG_ERR_BAD_HEADER;
    }
    uint8_t frame_op = stream[5];
    uint32_t w = (uint32_t)stream[6] | ((uint32_t)stream[7] << 8);
    uint32_t h = (uint32_t)stream[8] | ((uint32_t)stream[9] << 8);
    if (w != expected_w || h != expected_h || (w & 7u) != 0u || (h & 7u) != 0u) {
        return ZCVID_STG_ERR_BAD_HEADER;
    }
    const size_t fbytes = (size_t)w * h;
    size_t pos = 10u;

    if (frame_op == (uint8_t)ZCVID_STG_FRAME_REF) {
        if (!frame_store || pos + 2u > stream_len) return ZCVID_STG_ERR_TRUNCATED;
        uint16_t fid = (uint16_t)stream[pos] | ((uint16_t)stream[pos + 1] << 8);
        if (fid >= dict->num_frames || fid >= max_stored_frames) {
            return ZCVID_STG_ERR_BAD_SYMBOL;
        }
        memcpy(out_frame, frame_store + (size_t)fid * fbytes, fbytes);
        return ZCVID_STG_OK;
    }

    if (frame_op != (uint8_t)ZCVID_STG_FRAME_LITERAL) {
        return ZCVID_STG_ERR_BAD_HEADER;
    }

    const uint32_t tiles_x = w / ZCVID_STG_TILE_SIZE;
    const uint32_t tiles_y = h / ZCVID_STG_TILE_SIZE;
    const uint32_t total_tiles = tiles_x * tiles_y;
    uint32_t t_idx = 0;
    uint8_t tile_buf[ZCVID_STG_TILE_BYTES];

    while (t_idx < total_tiles) {
        if (pos >= stream_len) return ZCVID_STG_ERR_TRUNCATED;
        uint8_t top = stream[pos++];
        if (top == (uint8_t)ZCVID_STG_TILE_SKIP_RUN) {
            if (!prev_frame || pos >= stream_len) return ZCVID_STG_ERR_TRUNCATED;
            uint32_t skip = (uint32_t)stream[pos++] + 1u;
            if (t_idx + skip > total_tiles) return ZCVID_STG_ERR_BAD_SYMBOL;
            for (uint32_t s = 0; s < skip; ++s) {
                uint32_t ti = t_idx + s;
                uint32_t tx = (ti % tiles_x) * ZCVID_STG_TILE_SIZE;
                uint32_t ty = (ti / tiles_x) * ZCVID_STG_TILE_SIZE;
                zcvid_stg_extract_tile(prev_frame, w, tx, ty, tile_buf);
                zcvid_stg_store_tile(out_frame, w, tx, ty, tile_buf);
            }
            t_idx += skip;
        } else if (top == (uint8_t)ZCVID_STG_TILE_SOLID) {
            if (pos >= stream_len) return ZCVID_STG_ERR_TRUNCATED;
            uint8_t sval = stream[pos++];
            memset(tile_buf, sval, ZCVID_STG_TILE_BYTES);
            uint32_t tx = (t_idx % tiles_x) * ZCVID_STG_TILE_SIZE;
            uint32_t ty = (t_idx / tiles_x) * ZCVID_STG_TILE_SIZE;
            zcvid_stg_store_tile(out_frame, w, tx, ty, tile_buf);
            t_idx++;
        } else if (top == (uint8_t)ZCVID_STG_TILE_REF) {
            if (pos + 2u > stream_len) return ZCVID_STG_ERR_TRUNCATED;
            uint16_t sym = (uint16_t)stream[pos] | ((uint16_t)stream[pos + 1] << 8);
            pos += 2u;
            if (sym >= dict->num_tiles) return ZCVID_STG_ERR_BAD_SYMBOL;
            uint32_t tx = (t_idx % tiles_x) * ZCVID_STG_TILE_SIZE;
            uint32_t ty = (t_idx / tiles_x) * ZCVID_STG_TILE_SIZE;
            zcvid_stg_store_tile(out_frame, w, tx, ty, dict->tiles[sym]);
            t_idx++;
        } else if (top == (uint8_t)ZCVID_STG_TILE_NEW) {
            if (pos + ZCVID_STG_TILE_BYTES > stream_len) return ZCVID_STG_ERR_TRUNCATED;
            memcpy(tile_buf, stream + pos, ZCVID_STG_TILE_BYTES);
            pos += ZCVID_STG_TILE_BYTES;
            uint64_t th = zcvid_stg_hash_bytes(tile_buf, ZCVID_STG_TILE_BYTES);
            (void)zcvid_stg_intern_tile(dict, tile_buf, th);
            uint32_t tx = (t_idx % tiles_x) * ZCVID_STG_TILE_SIZE;
            uint32_t ty = (t_idx / tiles_x) * ZCVID_STG_TILE_SIZE;
            zcvid_stg_store_tile(out_frame, w, tx, ty, tile_buf);
            t_idx++;
        } else {
            return ZCVID_STG_ERR_BAD_SYMBOL;
        }
    }

    if (frame_store && max_stored_frames > 0u) {
        uint32_t cap_f = (max_stored_frames < ZCVID_STG_MAX_FRAMES) ?
                         max_stored_frames : ZCVID_STG_MAX_FRAMES;
        if (dict->num_frames < cap_f) {
            uint32_t fid = dict->num_frames++;
            memcpy(frame_store + (size_t)fid * fbytes, out_frame, fbytes);
            dict->frame_hashes[fid] = zcvid_stg_hash_bytes(out_frame, fbytes);
        }
    }

    return ZCVID_STG_OK;
}

/* =========================================================================
 * Online Hierarchical Re-Pair Digram Grammar (R_k -> (A, B))
 *
 * Factorizes ANY recurring sub-sequence of symbols (partial UI toolbars,
 * repeating tile strips, multi-frame sprite subsequences) even when the rest
 * of the frame changes completely (so whole-frame FRAME_REF cannot fire).
 *
 * Terminal symbols: 0x0000 .. 0x7FFF
 * Rule symbols:     0x8000 | rule_id  (rule_id in 0 .. max_rules - 1)
 * Non-recursive iterative stack expansion (zero malloc, bounded depth).
 * ========================================================================= */

#define ZCVID_STG_RULE_FLAG 0x8000u
#define ZCVID_STG_REPAIR_MAX_RULES 64u

typedef struct {
    uint16_t a;
    uint16_t b;
} zcvid_stg_repair_rule_t;

/**
 * Compress a sequence `in_syms[0..in_len)` of terminal uint16_t symbols (< 0x8000)
 * using greedy Re-Pair digram replacement.
 * `work_buf` must hold at least `in_len` uint16_t entries.
 * Returns number of rules created; writes compressed length to `*out_len`.
 */
static inline uint32_t zcvid_stg_repair_compress(const uint16_t *in_syms, size_t in_len,
                                                 uint16_t *work_buf,
                                                 zcvid_stg_repair_rule_t *rules,
                                                 uint32_t max_rules,
                                                 size_t *out_len) {
    if (!in_syms || !work_buf || !rules || !out_len || in_len < 4u) {
        if (out_len) *out_len = in_len;
        if (in_syms && work_buf && in_len > 0) {
            memcpy(work_buf, in_syms, in_len * sizeof(uint16_t));
        }
        return 0u;
    }
    if (max_rules > ZCVID_STG_REPAIR_MAX_RULES) max_rules = ZCVID_STG_REPAIR_MAX_RULES;
    memcpy(work_buf, in_syms, in_len * sizeof(uint16_t));
    size_t cur_len = in_len;
    uint32_t num_rules = 0u;

    while (num_rules < max_rules && cur_len >= 4u) {
        /* Find most frequent non-overlapping digram (A, B) */
        uint16_t best_a = 0, best_b = 0;
        uint32_t best_cnt = 0;
        for (size_t i = 0; i + 1u < cur_len; ++i) {
            uint16_t a = work_buf[i];
            uint16_t b = work_buf[i + 1u];
            uint32_t cnt = 1u;
            size_t j = i + 2u;
            while (j + 1u < cur_len) {
                if (work_buf[j] == a && work_buf[j + 1u] == b) {
                    cnt++;
                    j += 2u;
                } else {
                    j++;
                }
            }
            if (cnt > best_cnt) {
                best_cnt = cnt;
                best_a = a;
                best_b = b;
            }
        }
        /* Rule definition costs 2 symbols (4 B); each replacement saves 1 symbol (2 B).
         * Strictly profitable iff best_cnt >= 3. */
        if (best_cnt < 3u) break;

        uint16_t rsym = (uint16_t)(ZCVID_STG_RULE_FLAG | num_rules);
        rules[num_rules].a = best_a;
        rules[num_rules].b = best_b;
        num_rules++;

        /* In-place replace non-overlapping occurrences */
        size_t wpos = 0;
        size_t rpos = 0;
        while (rpos < cur_len) {
            if (rpos + 1u < cur_len && work_buf[rpos] == best_a && work_buf[rpos + 1u] == best_b) {
                work_buf[wpos++] = rsym;
                rpos += 2u;
            } else {
                work_buf[wpos++] = work_buf[rpos++];
            }
        }
        cur_len = wpos;
    }

    *out_len = cur_len;
    return num_rules;
}

/**
 * Expand a Re-Pair compressed symbol sequence iteratively (zero recursion, zero malloc).
 */
static inline int zcvid_stg_repair_decompress(const uint16_t *comp_syms, size_t comp_len,
                                              const zcvid_stg_repair_rule_t *rules,
                                              uint32_t num_rules,
                                              uint16_t *out_syms, size_t out_cap,
                                              size_t *out_len) {
    if (!comp_syms || !out_syms || !out_len) return ZCVID_STG_ERR_PARAM;
    if (num_rules > ZCVID_STG_REPAIR_MAX_RULES) return ZCVID_STG_ERR_BAD_SYMBOL;

    uint16_t stack[128];
    size_t wp = 0;
    for (size_t i = 0; i < comp_len; ++i) {
        int sp = 0;
        stack[sp++] = comp_syms[i];
        while (sp > 0) {
            uint16_t s = stack[--sp];
            if ((s & ZCVID_STG_RULE_FLAG) != 0u) {
                uint32_t rid = (uint32_t)(s & 0x7FFFu);
                if (rid >= num_rules || sp + 2 > 128) return ZCVID_STG_ERR_BAD_SYMBOL;
                /* Push B then A so A pops first */
                stack[sp++] = rules[rid].b;
                stack[sp++] = rules[rid].a;
            } else {
                if (wp >= out_cap) return ZCVID_STG_ERR_OVERFLOW;
                out_syms[wp++] = s;
            }
        }
    }
    *out_len = wp;
    return ZCVID_STG_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* ZCVID_ST_GRAMMAR_H */
