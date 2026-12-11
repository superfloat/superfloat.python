"""The launch-plan race check (sf.kernels._races) and its use before every chip matmul launch.

Two units writing the same address in one launch is undefined behaviour on the chip, with no
hardware check (Alosh, 9 Dec 2026): the driver must forbid it, prove plans race-free before launch,
and have tests that exercise the error.  The last two tests here run on superfloat.sim (skipped
without it) and show what goes wrong when the check is switched off.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from sf.kernels import _races as R
from sf.kernels import _chipmm as C


def test_a_clean_plan_passes_with_a_proof():
    plan = R.LaunchPlan()
    for u in range(4):
        plan.read(f"mxu{u}", 0x0000, 256, "shared x").read(f"mxu{u}", 0x1000 + 512 * u, 512, "weights")
        plan.write(f"mxu{u}", 0x4000 + 64 * u, 64, "outputs")
    proof = R.check(plan)
    assert proof.units == 4 and proof.words_written == 256 and "race-free" in str(proof)


def test_two_units_writing_one_word_is_refused():
    plan = R.LaunchPlan().write("mxu0", 0x2000, 8, "y").write("mxu1", 0x2007, 8, "y")
    with pytest.raises(R.SFRaceError, match=r"write / write race on 0x2007\.\.0x2007.*mxu0.*mxu1"):
        R.check(plan)


def test_reading_another_units_output_is_refused():
    plan = R.LaunchPlan().write("mxu0", 0x3000, 16, "y").read("mxu1", 0x300F, 4, "x")
    with pytest.raises(R.SFRaceError, match="read / write race on 0x300F..0x300F"):
        R.check(plan)


def test_one_unit_may_reuse_its_own_words():
    plan = R.LaunchPlan().write("mxu0", 0x100, 32).read("mxu0", 0x100, 32).write("mxu0", 0x110, 8)
    R.check(plan)


def test_shared_reads_are_fine():
    plan = R.LaunchPlan().read("a", 0, 100).read("b", 50, 100).read("c", 0, 200)
    assert R.check(plan).pairs_compared == 3


def test_address_space_and_reserved_window():
    with pytest.raises(R.SFRaceError, match="outside the 16-bit address space"):
        R.check(R.LaunchPlan().write("mxu0", 0xFFF8, 16))
    R.check(R.LaunchPlan().write("b0", 0xFFC0, 8), target="v4.10")             # no reserved window on v4.10
    with pytest.raises(R.SFRaceError, match="scratchpad window"):
        R.check(R.LaunchPlan().write("b0", 0xFFC0, 8), target="v4.9.2")
    with pytest.raises(R.SFRaceError, match="alias"):
        R.check(R.LaunchPlan().scratch("mxu0", 60, 8))                         # Ra[5:0]: 64 words
    R.check(R.LaunchPlan().scratch("mxu0", 0, 64).scratch("mxu1", 0, 64))     # private to each unit


# A made-up production-style map (the real one is still being settled, Alosh 11 Dec, answer 5):
# shared HBM and SRAM, per-core scratchpad and accumulators, and an unmapped gap.
PROD = R.MemoryMap("made-up 32-bit map", 32, (
    R.Region("HBM", 0x0000_0000, 0x4000_0000),
    R.Region("SRAM", 0x4000_0000, 0x0100_0000),
    R.Region("scratchpad", 0x5000_0000, 0x1000, per_unit=True),
    R.Region("accumulators", 0x5100_0000, 0x2_0000, per_unit=True),
    R.Region("boot ROM", 0x6000_0000, 0x1000, reserved=True)))


def test_the_address_width_and_regions_are_settings():
    plan = R.LaunchPlan()
    for u in range(4):
        plan.read(f"core{u}", 0x0000_1000, 4096, "weights in HBM").write(f"core{u}", 0x4000_0000 + 64 * u, 64, "y")
        plan.write(f"core{u}", 0x5100_0000, 0x2_0000, "own accumulators").write(f"core{u}", 0x5000_0000, 64, "own scratch")
    proof = R.check(plan, PROD)
    assert proof.units == 4 and proof.words_written == 256        # private regions are not raced


def test_a_shared_region_still_races_on_a_wide_map():
    plan = R.LaunchPlan().write("core0", 0x4000_0010, 8).write("core1", 0x4000_0014, 8)
    with pytest.raises(R.SFRaceError, match="write / write race on 0x40000014..0x40000017"):
        R.check(plan, PROD)


def test_a_range_must_stay_inside_one_region():
    with pytest.raises(R.SFRaceError, match="not inside one region of the made-up 32-bit map .*HBM and SRAM"):
        R.check(R.LaunchPlan().read("core0", 0x3FFF_FFF0, 32), PROD)
    with pytest.raises(R.SFRaceError, match="touches no region"):
        R.check(R.LaunchPlan().read("core0", 0x4800_0000, 8), PROD)
    with pytest.raises(R.SFRaceError, match=r"boot ROM \(reserved\)"):
        R.check(R.LaunchPlan().read("core0", 0x6000_0000, 8), PROD)
    with pytest.raises(R.SFRaceError, match="outside the 32-bit address space"):
        R.check(R.LaunchPlan().read("core0", 0xFFFF_FFF8, 16), PROD)


def test_a_memory_map_needs_sensible_regions():
    with pytest.raises(ValueError, match="overlap"):
        R.MemoryMap("bad", 16, (R.Region("a", 0, 100), R.Region("b", 50, 100)))
    with pytest.raises(ValueError, match="outside the 8-bit space"):
        R.MemoryMap("bad", 8, (R.Region("a", 200, 100),))
    with pytest.raises(ValueError, match="unknown target"):
        R.check(R.LaunchPlan(), "v9")


def test_every_problem_is_listed():
    plan = R.LaunchPlan().write("a", 0, 4).write("b", 2, 4).write("c", 3, 4)
    with pytest.raises(R.SFRaceError, match=r"\(3 problems\)"):
        R.check(plan)


SMALL = R.MemoryMap("made-up 16-bit map", 16, (R.Region("shared", 0, 120), R.Region("own", 120, 60, per_unit=True),
                                                  R.Region("rom", 0xFF80, 0x40, reserved=True)))


def test_the_check_agrees_with_a_word_by_word_check_on_random_plans():
    """The sweep is the definition: on 3,000 random plans it says race-free exactly when a word-by-word
    walk does (so a passing check is a proof for that plan, not a sample)."""
    rng = np.random.default_rng(12)
    seen = {True: 0, False: 0}
    for _ in range(3000):
        plan = R.LaunchPlan()
        for _ in range(int(rng.integers(1, 7))):
            kind = ["read", "write", "scratch"][int(rng.choice(3, p=[0.45, 0.45, 0.10]))]
            start = int(rng.integers(-2, 90)) if kind == "scratch" else int(rng.integers(0xFF80, 0x10000)) \
                if rng.random() < 0.05 else int(rng.integers(0, 300))
            getattr(plan, kind)(f"u{int(rng.integers(0, 4))}", start, int(rng.integers(1, 40)))
        target = ["v4.9.2", "v4.10", SMALL][int(rng.integers(0, 3))]
        try:
            R.check(plan, target)
            ok = True
        except R.SFRaceError:
            ok = False
        assert ok == R.brute_force(plan, target), plan
        seen[ok] += 1
    assert seen[True] > 300 and seen[False] > 300          # both outcomes well covered


def test_window_plans_from_the_chip_matmul_layout():
    # two blocks sharing x and weights, own POP operands and outputs: race-free
    regions = [(0, 0x80, 64, 0x100, 512, 0x300, 0x340, 64), (1, 0x80, 64, 0x100, 512, 0x380, 0x3C0, 64)]
    assert R.check(C.window_plan(regions), "v4.9.2").units == 2
    # the same two blocks given one output region: refused before launch
    regions[1] = (1, 0x80, 64, 0x100, 512, 0x380, 0x340, 64)
    with pytest.raises(R.SFRaceError, match="block 0 writes.*block 1 writes"):
        R.check(C.window_plan(regions), "v4.9.2")


# --- on superfloat.sim: the check runs before every launch, and the error it stops is real ----------

@pytest.fixture(scope="module")
def mm():
    pytest.importorskip("superfloat_sim")
    if not os.environ.get("SUPERFLOAT_GPU"):
        pytest.skip("needs a superfloat.gpu checkout (SUPERFLOAT_GPU)")
    return C.ChipMatmul()


def test_every_chip_matmul_launch_is_proved_race_free(mm):
    rng = np.random.default_rng(3)
    for M, K, N in [(1, 64, 40), (16, 32, 24), (40, 48, 64)]:
        mm(rng.integers(-99, 100, (M, K)), rng.integers(-99, 100, (K, N)), -6, 16)
        assert mm.last_proof is not None and mm.last_proof.units == min(C.MAX_BLOCKS, mm.last_proof.units)


def test_two_blocks_writing_one_output_region_corrupt_a_result(mm):
    """The error condition, run on the chip model with the check bypassed: block 1 is pointed at block
    0's outputs.  The plan check refuses it; forced through, block 0's answer is lost (overwritten)."""
    rng = np.random.default_rng(7)
    K, bits = 32, 16
    A = rng.integers(-2000, 2000, (C.N, K))
    W0, W1 = rng.integers(-2000, 2000, (K, C.N)), rng.integers(-2000, 2000, (K, C.N))
    prog = mm.K.gemm_program(K, C.unit_for(bits), bits, packed=False)[0]
    win = C._Window()
    xb = win.alloc(K * C.N, no_cross=True); win.put(xb, C.act_words(C.encode(A, bits)))
    wb0 = win.alloc(K * C.N); win.put(wb0, C.weight_words(C.encode(W0, bits), bits))
    wb1 = win.alloc(K * C.N); win.put(wb1, C.weight_words(C.encode(W1, bits), bits))
    pops = (np.arange(C.N)[:, None] << 8) | (np.full((C.N, C.N), -8) & 63)
    sb0 = win.alloc(64); win.put(sb0, pops.reshape(-1))
    sb1 = win.alloc(64); win.put(sb1, pops.reshape(-1))
    yb = win.alloc(64)                                              # ONE output region for both blocks
    win.put(0, [xb, wb0, yb, sb0]); win.put(4, [xb, wb1, yb, sb1]); win.blocks = 2
    regions = [(0, xb, K * C.N, wb0, K * C.N, sb0, yb, 64), (1, xb, K * C.N, wb1, K * C.N, sb1, yb, 64)]
    with pytest.raises(R.SFRaceError, match="write / write race"):
        R.check(C.window_plan(regions), "v4.9.2")
    # forced through: what lands in the shared region is one block's answer; the other one is gone
    from sf import _linalg
    from sf._format import FORMATS
    ref0 = _linalg.matmul_wide_codes(FORMATS[bits], A, W0, -8, mx="v4.9.2")[0]
    ref1 = _linalg.matmul_wide_codes(FORMATS[bits], A, W1, -8, mx="v4.9.2")[0]
    assert not np.array_equal(ref0, ref1)
    mm._launch(prog, win)
    got = C.decode(mm.chip.memory()[yb:yb + 64], bits).reshape(C.N, C.N)
    # measured 9 Dec 2026: block 1 (the later block) overwrites all 64 of block 0's outputs, and the
    # launch ends normally (no timeout, no flag): the loss is silent, which is why the plan check exists
    assert np.array_equal(got, ref1) and not np.array_equal(got, ref0)
    assert not mm.report.launches[-1]["timed_out"]
