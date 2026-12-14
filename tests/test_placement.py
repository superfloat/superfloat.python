"""The placement check (sf.kernels._placement) on one-engine targets.

Rules (today's v4.10 core): same-input blocks may share rows (column splitting); columns are never
shared; different inputs need their own rows and columns (block-diagonal packing).  The targets below
are made up for the tests, except V410_2NM.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sf.kernels import _placement as P
from sf.kernels._target import V410_2NM, Target

ONE = replace(V410_2NM, name="test-one", cores=4)


def pl(t=ONE):
    return P.Placement(t)


# ---------- one engine (today's core) ----------

def test_two_diagonal_blocks_pass_and_fill_half_the_core():
    rep = P.check(pl().add("A", core=0, turn=0, row=0, col=0, rows=64, cols=64)
                      .add("B", core=0, turn=0, row=64, col=64, rows=64, cols=64))
    assert rep.busy[(0, 0)] == 0.5 and "placement ok on test-one" in str(rep)


def test_column_split_same_input_may_share_rows():
    rep = P.check(pl().add("q", core=0, turn=0, row=0, col=0, rows=128, cols=32, input="x")
                      .add("k", core=0, turn=0, row=0, col=32, rows=128, cols=32, input="x")
                      .add("v", core=0, turn=0, row=0, col=64, rows=128, cols=64, input="x"))
    assert rep.busy[(0, 0)] == 1.0


def test_sharing_rows_with_different_inputs_is_refused():
    p = pl().add("A", core=0, turn=0, row=0, col=0, rows=64, cols=32, input="x") \
            .add("B", core=0, turn=0, row=32, col=64, rows=64, cols=32, input="y")
    with pytest.raises(P.SFPlacementError, match=r"A and B share rows 32\.\.63 on core 0 in turn 0, but they read different inputs"):
        P.check(p)


def test_unnamed_inputs_count_as_different():
    p = pl().add("A", core=0, turn=0, row=0, col=0, rows=64, cols=32) \
            .add("B", core=0, turn=0, row=0, col=64, rows=64, cols=32)
    with pytest.raises(P.SFPlacementError, match="different inputs"):
        P.check(p)


def test_sharing_columns_is_refused_even_with_the_same_input():
    p = pl().add("A", core=0, turn=0, row=0, col=0, rows=32, cols=64, input="x") \
            .add("B", core=0, turn=0, row=64, col=60, rows=32, cols=8, input="x")
    with pytest.raises(P.SFPlacementError, match=r"share columns 60\.\.63 .*totals would mix"):
        P.check(p)


def test_a_target_without_column_splitting_refuses_shared_rows():
    t = replace(ONE, name="no-split", column_split=False)
    p = P.Placement(t).add("q", core=0, turn=0, row=0, col=0, rows=128, cols=32, input="x") \
                      .add("k", core=0, turn=0, row=0, col=32, rows=128, cols=32, input="x")
    with pytest.raises(P.SFPlacementError, match="no column splitting"):
        P.check(p)


def test_a_target_without_block_diagonal_refuses_two_inputs_at_once():
    t = replace(ONE, name="no-diag", block_diagonal=False)
    p = P.Placement(t).add("A", core=0, turn=0, row=0, col=0, rows=32, cols=32, input="x") \
                      .add("B", core=0, turn=0, row=32, col=32, rows=32, cols=32, input="y")
    with pytest.raises(P.SFPlacementError, match="no block-diagonal packing"):
        P.check(p)


def test_overlapping_cells_are_refused():
    p = pl().add("A", core=0, turn=0, row=0, col=0, rows=33, cols=33, input="x") \
            .add("B", core=0, turn=0, row=32, col=32, rows=8, cols=8, input="x")
    with pytest.raises(P.SFPlacementError, match="the same cells"):
        P.check(p)


def test_any_size_and_position_is_fine_on_one_engine():
    rep = P.check(pl().add("odd", core=0, turn=0, row=3, col=5, rows=30, cols=17)
                      .add("one", core=0, turn=0, row=100, col=100, rows=1, cols=1))
    assert rep.busy[(0, 0)] == pytest.approx((30 * 17 + 1) / 16384)


def test_taking_turns_reuses_the_same_spot_and_busy_is_weighted_by_cycles():
    rep = P.check(pl().add("A", core=0, turn=0, row=0, col=0, rows=128, cols=128, cycles=300)
                      .add("B", core=0, turn=1, row=0, col=0, rows=32, cols=32, cycles=100))
    assert rep.overall[0] == pytest.approx((1.0 * 300 + 1 / 16 * 100) / 400)


def test_other_cores_do_not_clash_and_the_chip_figure_adds_them_up():
    rep = P.check(pl().add("A", core=0, turn=0, row=0, col=0, rows=128, cols=128)
                      .add("B", core=1, turn=0, row=0, col=0, rows=128, cols=128))
    assert rep.chip_busy[0] == 0.5


def test_a_small_and_a_rectangular_core():
    small = Target("test-small", cores=2, rows=16, cols=16)
    with pytest.raises(P.SFPlacementError, match=r"outside the core's 16 x 16 array on test-small"):
        P.check(P.Placement(small).add("A", core=0, turn=0, row=0, col=0, rows=32, cols=8))
    with pytest.raises(P.SFPlacementError, match=r"test-small has cores 0\.\.1"):
        P.check(P.Placement(small).add("A", core=2, turn=0, row=0, col=0, rows=8, cols=8))
    wide = Target("test-wide", cores=1, rows=64, cols=256)
    rep = P.check(P.Placement(wide).add("A", core=0, turn=0, row=0, col=0, rows=64, cols=128))
    assert rep.map(0, 0).splitlines()[0] == " ".join(["A"] * 8 + ["."] * 8)


def test_targets_need_real_numbers():
    for bad in (dict(cores=0), dict(rows=0), dict(acc_words=0)):
        with pytest.raises(ValueError):
            replace(V410_2NM, **bad)
    assert "128 cores of 128 x 128, one engine" in str(V410_2NM)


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


def _random_target(rng):
    rows, cols = int(rng.choice([16, 32, 64, 96, 128])), int(rng.choice([16, 32, 64, 128]))
    return Target("rand", cores=int(rng.integers(1, 4)), rows=rows, cols=cols,
                  column_split=bool(rng.random() < 0.8), block_diagonal=bool(rng.random() < 0.8))


def test_the_check_agrees_with_a_line_by_line_check_on_random_targets_and_layouts():
    rng = np.random.default_rng(11)
    seen = {True: 0, False: 0}
    for _ in range(3000):
        t = _random_target(rng)
        p = P.Placement(t)
        step = 1
        for k in range(int(rng.integers(1, 6))):
            rows = step * int(rng.integers(1, t.rows // step // 2 + 2))
            cols = step * int(rng.integers(1, t.cols // step // 2 + 2))
            p.add(f"J{k}", core=int(rng.integers(0, t.cores + 1 if rng.random() < 0.1 else t.cores)),
                  turn=int(rng.integers(0, 2)), row=step * int(rng.integers(0, t.rows // step)),
                  col=step * int(rng.integers(0, t.cols // step)), rows=rows, cols=cols,
                  input=str(rng.choice(["x", "y", ""])) or None)
        try:
            P.check(p)
            ok = True
        except P.SFPlacementError:
            ok = False
        assert ok == P.brute_force(p), (t, p.blocks)
        seen[ok] += 1
    assert seen[True] > 300 and seen[False] > 300
