"""Golden vectors for MIFQ streams (sf.mifq): the v4.10 MX engine's fixed-width (CFG N) and per-block-width
(CFG[2] BW) layouts. Each case: lanes, bits, layout, the codes ([steps][lanes], sf's signed codes) and the FIFO entries
the chip must be pushed (hex, lane 0 first), plus each step's entry need for the per-block layout.

    python tools/gen_golden_mifq.py          # writes spec/golden/mifq/streams.json

The chip (superfloat.gpu research/v4.10-blockw: sfn_unpack_bw) and superfloat.sim (v4.10, blockw) read these same
entries back to the same codes. Superfloat Private Limited, SDK licence.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from sf import mifq  # noqa: E402
from spec.ops import SPEC_VERSION  # noqa: E402


def codes_for(rng, L, bits, steps, kind):
    lim = (1 << (bits - 1)) - 1
    out = []
    for st in range(steps):
        if kind == "uniform":
            row = [rng.randint(-lim, lim) for _ in range(L)]
        elif kind == "narrow":
            row = [rng.randint(-3, 3) for _ in range(L)]
        elif kind == "zero":
            row = [0] * L
        elif kind == "full":
            row = [rng.choice([lim, -lim]) for _ in range(L)]
        else:   # mixed: one scale per 16-code block, full-width blocks among narrow ones (codes across word edges)
            if st % (16 // L) == 0:
                sc = rng.choice([0, 1, 5, 40, lim, lim])
            row = [rng.randint(-min(sc, lim), min(sc, lim)) for _ in range(L)]
        out.append(row)
    return np.array(out, dtype=np.int64)


def main():
    rng = random.Random(0x41B)
    cases = []
    for L in (8, 16):
        for bits in (4, 6, 8, 12, 13, 16):
            for steps, kind in ((1, "uniform"), (64, "zero"), (64, "full"), (65, "narrow"), (130, "mixed"),
                                (97, "uniform")):
                c = codes_for(rng, L, bits, steps, kind)
                for bw in (True, False):
                    e = mifq.pack(c, bits, bw)
                    case = {"lanes": L, "bits": bits, "layout": "block" if bw else "fixed", "kind": kind,
                            "codes": c.tolist(), "entries": ["".join(f"{int(w):04x}" for w in row) for row in e]}
                    if bw:
                        case["need"] = mifq.entry_need(c, bits)
                        case["widths"] = [int(w) for w in mifq.block_widths(c, bits)]
                    cases.append(case)
    doc = {"op": "mifq", "spec_version": SPEC_VERSION,
           "format": ("codes are sf's signed codes k (value k / 2^(bits-1)), [steps][lanes]; entries are the FIFO "
                      "entries in push order, each lanes x 16-bit words in hex, lane 0 first; layout fixed = CFG N, "
                      "block = CFG[2] BW (16-code blocks, 4-bit headers w - 1, a header entry per 64 steps); need[k] = "
                      "entries that must be pushed before step k can be taken"),
           "cases": cases}
    out = ROOT / "spec" / "golden" / "mifq" / "streams.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print("wrote", out, len(cases), "cases", out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
