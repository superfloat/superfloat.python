"""The MXU placement check (sf.kernels._placement): workloads on sub-blocks of the 128 x 128 array.

Rule (Alosh, 10 Dec 2026): two workloads running at the same time cannot share a row or a column of
one MXU; clashing workloads run one after the other.  Any i x j block from 1 to 128 is allowed;
32-aligned blocks are the fastest.
"""
from __future__ import annotations

import numpy as np
import pytest

from sf.kernels import _placement as P


def test_two_diagonal_blocks_pass_and_fill_half_the_array():
    pl = P.Placement().add("A", mxu=0, turn=0, row=0, col=0, rows=64, cols=64) \
                      .add("B", mxu=0, turn=0, row=64, col=64, rows=64, cols=64)
    rep = P.check(pl)
    assert rep.busy[(0, 0)] == 0.5 and rep.unaligned == []
    assert "50.0% of the array" in str(rep)


def test_the_whole_array_is_one_block():
    rep = P.check(P.Placement().add("W", mxu=3, turn=0, row=0, col=0, rows=128, cols=128))
    assert rep.busy[(3, 0)] == 1.0


def test_four_macros_on_the_diagonal():
    pl = P.Placement()
    for k in range(4):
        pl.add(f"M{k}", mxu=0, turn=0, row=32 * k, col=32 * k, rows=32, cols=32)
    assert P.check(pl).busy[(0, 0)] == 0.25          # the most that fits: 4 x 1,024 of 16,384


def test_sharing_rows_is_refused():
    pl = P.Placement().add("A", mxu=0, turn=0, row=0, col=0, rows=64, cols=32) \
                      .add("B", mxu=0, turn=0, row=32, col=64, rows=64, cols=32)
    with pytest.raises(P.SFPlacementError, match=r"A and B share rows 32\.\.63 on MXU 0 in turn 0"):
        P.check(pl)


def test_sharing_columns_is_refused():
    pl = P.Placement().add("A", mxu=0, turn=0, row=0, col=0, rows=32, cols=64) \
                      .add("B", mxu=0, turn=0, row=64, col=60, rows=32, cols=8)
    with pytest.raises(P.SFPlacementError, match=r"share columns 60\.\.63"):
        P.check(pl)


def test_overlapping_cells_are_refused_even_with_the_one_line_option():
    pl = P.Placement().add("A", mxu=0, turn=0, row=0, col=0, rows=33, cols=33) \
                      .add("B", mxu=0, turn=0, row=32, col=32, rows=8, cols=8)
    with pytest.raises(P.SFPlacementError, match="the same cells"):
        P.check(pl, shared_line_ok=True)


def test_one_shared_line_waits_for_alosh():
    pl = P.Placement().add("A", mxu=0, turn=0, row=0, col=0, rows=33, cols=32) \
                      .add("B", mxu=0, turn=0, row=32, col=64, rows=32, cols=32)     # share row 32 only
    with pytest.raises(P.SFPlacementError, match="share row 32 on MXU 0"):
        P.check(pl)                                   # strict by default
    P.check(pl, shared_line_ok=True)                  # if Alosh says one line is fine


def test_taking_turns_reuses_the_same_spot():
    pl = P.Placement().add("A", mxu=0, turn=0, row=0, col=0, rows=128, cols=64, cycles=300) \
                      .add("B", mxu=0, turn=1, row=0, col=0, rows=128, cols=64, cycles=100)
    rep = P.check(pl)
    assert rep.busy == {(0, 0): 0.5, (0, 1): 0.5} and rep.overall[0] == 0.5


def test_busy_over_turns_is_weighted_by_cycles():
    pl = P.Placement().add("A", mxu=0, turn=0, row=0, col=0, rows=128, cols=128, cycles=300) \
                      .add("B", mxu=0, turn=1, row=0, col=0, rows=32, cols=32, cycles=100)
    assert P.check(pl).overall[0] == pytest.approx((1.0 * 300 + 1 / 16 * 100) / 400)


def test_other_mxus_do_not_clash():
    pl = P.Placement().add("A", mxu=0, turn=0, row=0, col=0, rows=128, cols=128) \
                      .add("B", mxu=1, turn=0, row=0, col=0, rows=128, cols=128)
    rep = P.check(pl)
    assert rep.busy[(0, 0)] == rep.busy[(1, 0)] == 1.0


def test_any_size_is_allowed_and_unaligned_blocks_are_named():
    pl = P.Placement().add("odd", mxu=0, turn=0, row=3, col=5, rows=30, cols=17) \
                      .add("one", mxu=0, turn=0, row=100, col=100, rows=1, cols=1)
    rep = P.check(pl)
    assert rep.unaligned == ["odd", "one"] and "not 32-aligned" in str(rep)


def test_bad_blocks_are_refused():
    with pytest.raises(P.SFPlacementError, match="outside the 128 x 128 array"):
        P.check(P.Placement().add("A", mxu=0, turn=0, row=100, col=0, rows=64, cols=8))
    with pytest.raises(P.SFPlacementError, match="at least 1 row"):
        P.check(P.Placement().add("A", mxu=0, turn=0, row=0, col=0, rows=0, cols=8))
    with pytest.raises(P.SFPlacementError, match="used twice"):
        P.check(P.Placement().add("A", mxu=0, turn=0, row=0, col=0, rows=8, cols=8)
                             .add("A", mxu=0, turn=1, row=0, col=0, rows=8, cols=8))


def test_the_map_draws_the_layout():
    pl = P.Placement().add("A", mxu=0, turn=0, row=0, col=0, rows=64, cols=64) \
                      .add("B", mxu=0, turn=0, row=64, col=64, rows=64, cols=64)
    m = P.check(pl).map(0, 0, cell=32).splitlines()
    assert m == ["A A . .", "A A . .", ". . B B", ". . B B"]


def test_the_check_agrees_with_a_row_by_row_check_on_random_placements():
    rng = np.random.default_rng(10)
    seen = {True: 0, False: 0}
    for _ in range(3000):
        pl = P.Placement()
        for k in range(int(rng.integers(1, 5))):
            rows, cols = int(rng.integers(1, 70)), int(rng.integers(1, 70))
            pl.add(f"J{k}", mxu=int(rng.integers(0, 2)), turn=int(rng.integers(0, 2)),
                   row=int(rng.integers(0, 140 - rows)), col=int(rng.integers(0, 140 - cols)), rows=rows, cols=cols)
        line = bool(rng.random() < 0.5)
        try:
            P.check(pl, shared_line_ok=line)
            ok = True
        except P.SFPlacementError:
            ok = False
        assert ok == P.brute_force(pl, shared_line_ok=line), pl
        seen[ok] += 1
    assert seen[True] > 300 and seen[False] > 300
