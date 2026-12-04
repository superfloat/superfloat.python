"""MIFQ streams: sfN codes packed the way the chip's MX engine reads them (v4.10).

A stream is a sequence of FIFO entries, one 16-bit word per lane (PUSH, or LDX PUSH from memory), that the engine's
unpacker turns back into one code per lane per step for WLQ / MACQ. Lanes are the engine's threads: for weights lane c
is column c (one input index per step), for activations lane k is K lane k (one token per step).

Two layouts, chosen by the engine's CFG instruction:

* **Fixed width** (CFG N, ``block_widths=False``): each lane's codes back to back at N bits, most significant bit
  first, a code free to straddle two words. Entry k is word k of every lane.
* **Per-block widths** (CFG[2] BW, ``block_widths=True``): a *block* is 16 codes (16 / lanes consecutive steps of
  every lane). It is stored at width w = 1 + bit length of its largest magnitude (1 <= w <= N): a sign bit, then w - 1
  magnitude bits. Its 4-bit header holds w - 1. One *header entry* holds 4 x lanes headers (header j in lane j // 4's
  word, nibble j % 4 from the top), so it covers a *group* of 64 steps. The stream is header entry 0, group 0's data
  words, header entry 1, group 1's data words, ... with no padding: a group's codes start at the bit where the
  previous group's ended, and the header entry for group g + 1 follows the data word that holds group g's last bit.
  The last group is padded to 64 steps with zero codes (w = 1).

The format is lossless: unpacking gives the same codes at width N either way. Codes are signed integers k with
|k| <= 2^(N-1) - 1 (value k / 2^(N-1)), sf's code convention; the stream stores them sign-magnitude.

>>> import numpy as np, sf
>>> c = np.array([[1, -2, 0, 3, 0, 0, 0, 0]] * 64)
>>> e = sf.mifq.pack(c, 8)
>>> e.shape, sf.mifq.bits_per_value(c, 8)
((13, 8), 3.25)
>>> bool((sf.mifq.unpack(e, 8, 64) == c).all())
True

Superfloat Private Limited, SDK licence.
"""
from __future__ import annotations

import numpy as np

__all__ = ["GROUP_STEPS", "pack", "unpack", "block_widths", "entry_need", "bits_per_value"]

GROUP_STEPS = 64            # steps per header entry: 4 x lanes headers x (16 / lanes) steps per block


def _check(codes, bits):
    c = np.asarray(codes, dtype=np.int64)
    if c.ndim != 2 or c.shape[1] not in (8, 16):
        raise ValueError("codes must be [steps, lanes] with 8 or 16 lanes")
    if not 4 <= bits <= 16:
        raise ValueError("bits must be 4..16")
    lim = (1 << (bits - 1)) - 1
    if np.abs(c).max(initial=0) > lim:
        raise ValueError(f"a code is outside +-{lim} (sf{bits})")
    return c


def _sm(c, bits):
    """sign-magnitude N-bit codes"""
    return np.where(c < 0, (1 << (bits - 1)) | -c, c)


def _lane_words(bitrows, nwords):
    """bitrows: per lane a string of '0'/'1'; returns [nwords, lanes] uint16 (zero-padded)"""
    L = len(bitrows)
    out = np.zeros((nwords, L), dtype=np.uint16)
    for j, b in enumerate(bitrows):
        b = b.ljust(16 * nwords, "0")
        for k in range(nwords):
            out[k, j] = int(b[16 * k:16 * k + 16], 2)
    return out


def block_widths(codes, bits):
    """The stored width of every 16-code block (per-block layout), padded steps included."""
    c = _check(codes, bits)
    L = c.shape[1]
    S = 16 // L
    steps = -(-len(c) // GROUP_STEPS) * GROUP_STEPS
    m = np.zeros((steps, L), dtype=np.int64)
    m[:len(c)] = np.abs(c)
    blk = m.reshape(steps // S, S * L).max(axis=1)
    w = np.array([1 + int(x).bit_length() for x in blk])
    return np.minimum(w, bits)


def pack(codes, bits, block_widths=True):
    """Pack [steps, lanes] codes at sfN into FIFO entries ([entries, lanes] uint16, in push order)."""
    c = _check(codes, bits)
    L = c.shape[1]
    sm = _sm(c, bits)
    if not block_widths:
        rows = ["".join(format(int(v), f"0{bits}b") for v in sm[:, j]) for j in range(L)]
        return _lane_words(rows, -(-len(rows[0]) // 16))
    S = 16 // L
    w = _bw(c, bits)
    steps = len(w) * S
    pad = np.zeros((steps, L), dtype=np.int64)
    pad[:len(sm)] = sm
    rows = [[] for _ in range(L)]
    ends, pos = [], 0
    hdrs = []
    nb = GROUP_STEPS // S                                  # blocks per group
    for g in range(len(w) // nb):
        ent = np.zeros(L, dtype=np.uint16)
        for j in range(nb):
            ent[j // 4] |= (int(w[g * nb + j]) - 1) << (12 - 4 * (j % 4))
        hdrs.append(ent)
        for b in range(g * nb, (g + 1) * nb):
            wb = int(w[b])
            for st in range(b * S, (b + 1) * S):
                for j in range(L):
                    v = int(pad[st, j])
                    m = v & ((1 << (bits - 1)) - 1)
                    rows[j].append(str(v >> (bits - 1)) + (format(m, f"0{wb - 1}b") if wb > 1 else ""))
                pos += wb
        ends.append(pos)
    data = _lane_words(["".join(r) for r in rows], -(-pos // 16))
    out, nxt = [], 0
    for g, ent in enumerate(hdrs):
        out.append(ent)
        last = len(data) - 1 if g == len(hdrs) - 1 else (ends[g] + 15) // 16 - 1
        out.extend(data[nxt:last + 1])
        nxt = last + 1
    return np.array(out, dtype=np.uint16)


_bw = block_widths


def unpack(entries, bits, steps, block_widths=True):
    """Read a stream back the way the unpacker does (header entries routed by the word counter): [steps, lanes] codes."""
    e = np.asarray(entries, dtype=np.int64)
    L = e.shape[1]
    lanes = [[] for _ in range(L)]                         # per lane: the data bits received so far

    def feed(row):
        for j in range(L):
            lanes[j].append(format(int(row[j]), "016b"))

    out = np.zeros((steps, L), dtype=np.int64)
    mag = (1 << (bits - 1)) - 1
    if not block_widths:
        for row in e:
            feed(row)
        bs = ["".join(x) for x in lanes]
        for st in range(steps):
            for j in range(L):
                v = int(bs[j][st * bits:(st + 1) * bits], 2)
                out[st, j] = -(v & mag) if v >> (bits - 1) else v & mag
        return out
    S = 16 // L
    nb = GROUP_STEPS // S
    k, off, cur = 0, 0, 0                                  # entry index, the group's first bit, bit cursor
    st = 0
    while st < steps:
        hdr = e[k]
        k += 1
        ws = [((int(hdr[j // 4]) >> (12 - 4 * (j % 4))) & 15) + 1 for j in range(nb)]
        tot = off + S * sum(ws)
        nwords = -(-tot // 16) - (1 if off else 0)
        for row in e[k:k + nwords]:
            feed(row)
        k += nwords
        off = tot % 16
        bs = ["".join(x) for x in lanes]
        for b in range(nb):
            w = ws[b]
            for _ in range(S):
                if st < steps:
                    for j in range(L):
                        s = int(bs[j][cur])
                        m = int(bs[j][cur + 1:cur + w], 2) if w > 1 else 0
                        if m > mag:
                            raise ValueError("a block is wider than the codes' N")
                        out[st, j] = -m if s else m
                st += 1
                cur += w
    return out


def entry_need(codes, bits):
    """Per-block layout: for each step, how many entries (from the stream's start, header entries included) must be
    pushed before the unpacker can hand that step out (through the entry holding its last bit). A program feeding
    WLQ / MACQ keeps every take behind this and never more than 15 entries ahead of the last take's need."""
    c = _check(codes, bits)
    L = c.shape[1]
    S = 16 // L
    w = _bw(c, bits)
    need, pos = [], 0
    for k in range(len(c)):
        pos += int(w[k // S])
        need.append((pos - 1) // 16 + 1 + k // GROUP_STEPS + 1)
    return need


def bits_per_value(codes, bits, block_widths=True):
    """Stream bits per code (whole entries as pushed, header entries and padding included)."""
    c = np.asarray(codes)
    return 16.0 * len(pack(c, bits, block_widths)) / len(c)
