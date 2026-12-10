"""The placement check (sf.kernels._placement): workloads on sub-blocks of a chip's cores.

Rule (Alosh, 10 Dec 2026): two workloads running at the same time cannot share a row or a column of
one core; clashing workloads run one after the other.  Chips come in classes with different core
counts and core sizes, so every number comes from a ChipSpec.  The specs below are made up for the
tests (only ATREIDES_2NM is a real design point).
"""
from __future__ import annotations

import numpy as np
import pytest

from sf.kernels import _placement as P

SPEC = P.ChipSpec("test-128", cores=4, rows=128, cols=128)


def pl():
    return P.Placement(SPEC)


def test_two_diagonal_blocks_pass_and_fill_half_the_core():
    rep = P.check(pl().add("A", core=0, turn=0, row=0, col=0, rows=64, cols=64)
                      .add("B", core=0, turn=0, row=64, col=64, rows=64, cols=64))
    assert rep.busy[(0, 0)] == 0.5 and rep.off_preferred == []
    assert "50.0% of the core" in str(rep) and "placement ok on test-128" in str(rep)


def test_the_whole_core_is_one_block():
    rep = P.check(pl().add("W", core=3, turn=0, row=0, col=0, rows=128, cols=128))
    assert rep.busy[(3, 0)] == 1.0 and rep.chip_busy[0] == 0.25          # 1 of 4 cores


def test_four_blocks_on_the_diagonal():
    p = pl()
    for k in range(4):
        p.add(f"M{k}", core=0, turn=0, row=32 * k, col=32 * k, rows=32, cols=32)
    assert P.check(p).busy[(0, 0)] == 0.25


def test_sharing_rows_is_refused():
    p = pl().add("A", core=0, turn=0, row=0, col=0, rows=64, cols=32) \
            .add("B", core=0, turn=0, row=32, col=64, rows=64, cols=32)
    with pytest.raises(P.SFPlacementError, match=r"A and B share rows 32\.\.63 on core 0 in turn 0"):
        P.check(p)


def test_sharing_columns_is_refused():
    p = pl().add("A", core=0, turn=0, row=0, col=0, rows=32, cols=64) \
            .add("B", core=0, turn=0, row=64, col=60, rows=32, cols=8)
    with pytest.raises(P.SFPlacementError, match=r"share columns 60\.\.63"):
        P.check(p)


def test_overlapping_cells_are_refused_even_with_the_one_line_option():
    p = pl().add("A", core=0, turn=0, row=0, col=0, rows=33, cols=33) \
            .add("B", core=0, turn=0, row=32, col=32, rows=8, cols=8)
    with pytest.raises(P.SFPlacementError, match="the same cells"):
        P.check(p, shared_line_ok=True)


def test_one_shared_line_waits_for_alosh():
    p = pl().add("A", core=0, turn=0, row=0, col=0, rows=33, cols=32) \
            .add("B", core=0, turn=0, row=32, col=64, rows=32, cols=32)     # share row 32 only
    with pytest.raises(P.SFPlacementError, match="share row 32 on core 0"):
        P.check(p)                                    # strict by default
    P.check(p, shared_line_ok=True)                   # if Alosh says one line is fine


def test_taking_turns_reuses_the_same_spot():
    rep = P.check(pl().add("A", core=0, turn=0, row=0, col=0, rows=128, cols=64, cycles=300)
                      .add("B", core=0, turn=1, row=0, col=0, rows=128, cols=64, cycles=100))
    assert rep.busy == {(0, 0): 0.5, (0, 1): 0.5} and rep.overall[0] == 0.5


def test_busy_over_turns_is_weighted_by_cycles():
    rep = P.check(pl().add("A", core=0, turn=0, row=0, col=0, rows=128, cols=128, cycles=300)
                      .add("B", core=0, turn=1, row=0, col=0, rows=32, cols=32, cycles=100))
    assert rep.overall[0] == pytest.approx((1.0 * 300 + 1 / 16 * 100) / 400)


def test_other_cores_do_not_clash_and_the_chip_figure_adds_them_up():
    rep = P.check(pl().add("A", core=0, turn=0, row=0, col=0, rows=128, cols=128)
                      .add("B", core=1, turn=0, row=0, col=0, rows=128, cols=128))
    assert rep.busy[(0, 0)] == rep.busy[(1, 0)] == 1.0 and rep.chip_busy[0] == 0.5


def test_no_block_size_is_assumed():
    rep = P.check(pl().add("odd", core=0, turn=0, row=3, col=5, rows=30, cols=17)
                      .add("one", core=0, turn=0, row=100, col=100, rows=1, cols=1))
    assert rep.off_preferred == [] and "aligned" not in str(rep)


def test_a_preferred_block_is_only_a_hint():
    spec = P.ChipSpec("test-hint", cores=1, rows=128, cols=128, preferred_block=32)
    rep = P.check(P.Placement(spec).add("odd", core=0, turn=0, row=3, col=5, rows=30, cols=17)
                                   .add("ok", core=0, turn=0, row=64, col=64, rows=32, cols=64))
    assert rep.off_preferred == ["odd"] and "not 32-aligned" in str(rep)


def test_a_small_chip_has_a_small_board():
    small = P.ChipSpec("test-small", cores=2, rows=16, cols=16)
    rep = P.check(P.Placement(small).add("A", core=1, turn=0, row=0, col=0, rows=8, cols=8)
                                    .add("B", core=1, turn=0, row=8, col=8, rows=8, cols=8))
    assert rep.busy[(1, 0)] == 0.5 and rep.chip_busy[0] == 0.25
    with pytest.raises(P.SFPlacementError, match=r"outside the core's 16 x 16 array on test-small"):
        P.check(P.Placement(small).add("A", core=0, turn=0, row=0, col=0, rows=32, cols=8))
    with pytest.raises(P.SFPlacementError, match=r"test-small has cores 0\.\.1"):
        P.check(P.Placement(small).add("A", core=2, turn=0, row=0, col=0, rows=8, cols=8))


def test_a_rectangular_core():
    wide = P.ChipSpec("test-wide", cores=1, rows=64, cols=256)
    rep = P.check(P.Placement(wide).add("A", core=0, turn=0, row=0, col=0, rows=64, cols=128))
    assert rep.busy[(0, 0)] == 0.5
    assert rep.map(0, 0).splitlines()[0] == " ".join(["A"] * 8 + ["."] * 8)
    with pytest.raises(P.SFPlacementError, match="64 x 256"):
        P.check(P.Placement(wide).add("A", core=0, turn=0, row=0, col=0, rows=65, cols=8))


def test_a_spec_needs_real_numbers():
    for bad in (dict(cores=0, rows=8, cols=8), dict(cores=1, rows=0, cols=8), dict(cores=1, rows=8, cols=-1),
                dict(cores=1, rows=8, cols=8, preferred_block=0)):
        with pytest.raises(ValueError):
            P.ChipSpec("bad", **bad)
    assert "128 cores, each 128 x 128 (2,097,152 cells in all)" in str(P.ATREIDES_2NM)


def test_bad_blocks_are_refused():
    with pytest.raises(P.SFPlacementError, match="outside the core's 128 x 128 array"):
        P.check(pl().add("A", core=0, turn=0, row=100, col=0, rows=64, cols=8))
    with pytest.raises(P.SFPlacementError, match="at least 1 row"):
        P.check(pl().add("A", core=0, turn=0, row=0, col=0, rows=0, cols=8))
    with pytest.raises(P.SFPlacementError, match="used twice"):
        P.check(pl().add("A", core=0, turn=0, row=0, col=0, rows=8, cols=8)
                    .add("A", core=0, turn=1, row=0, col=0, rows=8, cols=8))


def test_the_map_draws_the_layout():
    rep = P.check(pl().add("A", core=0, turn=0, row=0, col=0, rows=64, cols=64)
                      .add("B", core=0, turn=0, row=64, col=64, rows=64, cols=64))
    assert rep.map(0, 0, cell=32).splitlines() == ["A A . .", "A A . .", ". . B B", ". . B B"]
    assert len(rep.map(0, 0).splitlines()) == 16                         # default: at most 16 across


def test_the_check_agrees_with_a_row_by_row_check_on_random_chips_and_placements():
    rng = np.random.default_rng(10)
    seen = {True: 0, False: 0}
    for _ in range(3000):
        spec = P.ChipSpec("rand", cores=int(rng.integers(1, 4)), rows=int(rng.integers(4, 160)),
                          cols=int(rng.integers(4, 160)))
        p = P.Placement(spec)
        for k in range(int(rng.integers(1, 5))):
            rows, cols = int(rng.integers(1, spec.rows // 2 + 2)), int(rng.integers(1, spec.cols // 2 + 2))
            p.add(f"J{k}", core=int(rng.integers(0, spec.cores + 1)), turn=int(rng.integers(0, 2)),
                  row=int(rng.integers(0, spec.rows + 8 - rows)), col=int(rng.integers(0, spec.cols + 8 - cols)),
                  rows=rows, cols=cols)
        line = bool(rng.random() < 0.5)
        try:
            P.check(p, shared_line_ok=line)
            ok = True
        except P.SFPlacementError:
            ok = False
        assert ok == P.brute_force(p, shared_line_ok=line), (spec, p.blocks)
        seen[ok] += 1
    assert seen[True] > 300 and seen[False] > 300
