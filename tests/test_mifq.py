"""sf.mifq: MIFQ streams for the v4.10 MX engine (fixed width and per-block widths), against the golden vectors and
the stream reader."""
import json
import random
from pathlib import Path

import numpy as np
import pytest

from sf import mifq

GOLDEN = json.loads((Path(__file__).resolve().parent.parent / "spec" / "golden" / "mifq" / "streams.json").read_text())


def _entries(case):
    L = case["lanes"]
    return np.array([[int(h[4 * j:4 * j + 4], 16) for j in range(L)] for h in case["entries"]], dtype=np.uint16)


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: f"L{c['lanes']}-sf{c['bits']}-{c['layout']}-"
                                                                f"{c['kind']}-{len(c['codes'])}")
def test_golden(case):
    c = np.array(case["codes"], dtype=np.int64)
    bw = case["layout"] == "block"
    e = mifq.pack(c, case["bits"], bw)
    assert e.tolist() == _entries(case).tolist()
    assert (mifq.unpack(_entries(case), case["bits"], len(c), bw) == c).all()
    if bw:
        assert mifq.entry_need(c, case["bits"]) == case["need"]
        assert [int(w) for w in mifq.block_widths(c, case["bits"])] == case["widths"]


@pytest.mark.parametrize("L", [8, 16])
@pytest.mark.parametrize("bits", [4, 7, 8, 11, 16])
def test_need_is_enough(L, bits):
    """Every step decodes from just the entries its need says (the program's pacing rule)."""
    rng = random.Random(bits * L)
    lim = (1 << (bits - 1)) - 1
    c = np.array([[rng.randint(-lim, lim) if rng.random() < 0.4 else rng.randint(-2, 2) for _ in range(L)]
                  for _ in range(150)])
    e = mifq.pack(c, bits)
    need = mifq.entry_need(c, bits)
    assert need == sorted(need) and need[-1] <= len(e)
    for k in (0, 1, 31, 63, 64, 100, 149):
        assert (mifq.unpack(e[:need[k]], bits, k + 1) == c[:k + 1]).all()


def test_sizes():
    """Header overhead is 0.25 bit per code; a block of small codes costs its width, not N."""
    c = np.zeros((64, 8), dtype=np.int64)
    assert mifq.bits_per_value(c, 8) == 16 * 5 / 64          # 1 header entry + 4 words of 1-bit codes
    assert mifq.bits_per_value(c, 8, block_widths=False) == 8.0
    full = np.full((64, 16), 127)
    assert mifq.bits_per_value(full, 8) == 16 * (1 + 32) / 64


def test_rejects():
    with pytest.raises(ValueError):
        mifq.pack(np.zeros((4, 4)), 8)                       # 4 lanes
    with pytest.raises(ValueError):
        mifq.pack(np.full((4, 8), 128), 8)                   # outside sf8
