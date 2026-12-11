"""Planner v0 (sf.kernels._planner): Alosh's five rules (11 Dec 2026), on today's core and on the
independent-rectangle design being tested.  Cycle figures are the planner's model (M + clear - 1 per
tile), not measurements.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sf.kernels._planner import Job, SFPlanError, plan
from sf.kernels._target import V410_2NM, Target, being_tested

ONE1 = replace(V410_2NM, name="one core", cores=1)


# rule 1: big dense layers get full tiles and as many tokens per tile as the accumulators allow

def test_one_full_tile_matches_the_measured_cost():
    for m, cycles in ((256, 407), (1024, 1175)):          # 63% and 87% useful: M / (M + 151)
        p = plan([Job("w", k=128, n=128, m=m)], ONE1)
        assert p.cycles == cycles and p.steps[0].kind == "full tiles"
        assert p.chip_use == pytest.approx(m / (m + 151))


def test_tokens_per_tile_stop_at_the_accumulator_limit():
    p = plan([Job("w", k=128, n=128, m=3000)], ONE1)
    s = p.steps[0]
    assert s.tokens_per_tile == 1024 and s.tiles == 3 and p.cycles == 1175 + 1175 + (952 + 151)


def test_a_big_layer_is_cut_into_full_width_stripes_spread_over_cores():
    p = plan([Job("ffn", k=768, n=768, m=4096)], V410_2NM)
    assert len(p.steps) == 6 and len({s.core for s in p.steps}) == 6
    s = p.steps[0]
    assert s.rect == (0, 0, 128, 128) and s.tiles == 6 * 4 and s.tokens_per_tile == 1024
    assert p.cycles == 4 * 6 * (1024 + 151)


# rule 2: problems sharing an input go side by side as column splits

def test_jobs_sharing_an_input_are_column_split_into_one_tile():
    qkv = [Job(n, k=128, n=32, m=64, input="x") for n in "qkv"]
    p = plan(qkv, ONE1)
    assert len(p.steps) == 1 and p.steps[0].parts == (("q", 32), ("k", 32), ("v", 32))
    assert p.cycles == 64 + 151
    alone = plan([Job(n, k=128, n=32, m=64) for n in "qkv"], ONE1)     # no shared input named
    assert alone.cycles == 3 * (64 + 151)


def test_a_wide_column_split_group_fills_whole_stripes():
    qkv = [Job(n, k=768, n=64, m=512, input="x") for n in "qkv"]       # 192 columns side by side
    p = plan(qkv, V410_2NM)
    assert [s.parts for s in p.steps] == [(("q", 64), ("k", 64)), (("v", 64),)]
    assert all(s.kind == "full tiles" and s.tiles == 6 for s in p.steps)


def test_jobs_naming_one_input_must_agree_on_k_and_m():
    with pytest.raises(SFPlanError, match="both read input 'x' but have different k or m"):
        plan([Job("a", k=128, n=8, m=4, input="x"), Job("b", k=64, n=8, m=4, input="x")], ONE1)


# rule 3: small independent problems go on separate rows and columns, sized to the grid

def test_small_jobs_are_packed_block_diagonally_on_todays_core():
    p = plan([Job(f"s{i}", k=32, n=32, m=64) for i in range(4)], ONE1)
    assert len({s.phase for s in p.steps}) == 1 and p.cycles == 64 + 151
    assert sorted(s.rect for s in p.steps) == [(32 * i, 32 * i, 32, 32) for i in range(4)]


def test_on_independent_rectangles_small_jobs_run_on_their_own_and_clear_faster():
    t = being_tested(32, 4, ONE1)
    p = plan([Job(f"s{i}", k=32, n=32, m=64) for i in range(4)], t)
    assert all(s.kind == "rectangle" for s in p.steps) and p.cycles == 64 + 35 - 1


def test_rectangles_are_sized_to_the_grid():
    for g, size in ((8, 24), (16, 32), (32, 32)):
        p = plan([Job("s", k=20, n=20, m=8)], being_tested(g, 4, ONE1))
        assert p.steps[0].rect[2:] == (size, size)


# rule 4: refills are staggered, so a finished rectangle reloads while others still stream

def test_a_finished_rectangle_reloads_while_a_long_one_streams():
    t = being_tested(32, 2, ONE1)
    jobs = [Job("A", k=32, n=32, m=1000)] + [Job(f"b{i}", k=32, n=32, m=100) for i in range(3)]
    p = plan(jobs, t)
    a = next(s for s in p.steps if s.piece == "A")
    bs = sorted((s for s in p.steps if s.piece != "A"), key=lambda s: s.start)
    assert {s.rect for s in bs} == {bs[0].rect} != {a.rect}                       # one rectangle for b0..b2
    assert [s.start for s in bs] == [0, 134, 268] and p.cycles == a.end == 1000 + 34
    turns = (1000 + 34) + (100 + 34)                                             # pairs in lock step
    assert p.cycles < turns


# rule 5: across cores, spread the work; dependent steps go in later launches

def test_dependent_jobs_go_in_later_launches():
    p = plan([Job("a", k=128, n=128, m=256), Job("b", k=128, n=128, m=256, after="a"),
              Job("c", k=128, n=128, m=256)], V410_2NM)
    assert {s.piece: s.launch for s in p.steps} == {"a": 0, "c": 0, "b": 1}
    assert p.launch_cycles == [407, 407] and p.cycles == 814


def test_bad_dependencies_and_names_are_refused():
    with pytest.raises(SFPlanError, match="circular dependency: a -> b -> a"):
        plan([Job("a", k=8, n=8, m=8, after="b"), Job("b", k=8, n=8, m=8, after="a")], ONE1)
    with pytest.raises(SFPlanError, match="waits for 'z'"):
        plan([Job("a", k=8, n=8, m=8, after="z")], ONE1)
    with pytest.raises(SFPlanError, match="used twice"):
        plan([Job("a", k=8, n=8, m=8), Job("a", k=8, n=8, m=8)], ONE1)
    with pytest.raises(SFPlanError, match="k must be at least 1"):
        Job("a", k=0, n=8, m=8)


def test_the_summary_reads_well():
    text = str(plan([Job("ffn", k=768, n=768, m=4096)], V410_2NM))
    assert text.startswith("plan on v4.10 core, 2 nm die: 1 jobs, 1 launches, 28,200 cycles (model)")
    assert "core 0, phase 0, full tiles: ffn#0 (128 x 128 at 0,0): 24 tiles, 1024 tokens per tile" in text


def _random_jobs(rng, t):
    jobs, names = [], []
    for i in range(int(rng.integers(1, 12))):
        if names and rng.random() < 0.3:                         # a column-split partner of an earlier job
            src = jobs[int(rng.integers(0, len(jobs)))]
            if src.input is not None:
                jobs.append(Job(f"j{i}", k=src.k, n=int(rng.integers(1, 200)), m=src.m, input=src.input))
                names.append(f"j{i}")
                continue
        big = rng.random() < 0.3
        k = int(rng.integers(1, 3 * t.rows if big else t.rows + 1))
        n = int(rng.integers(1, 3 * t.cols if big else t.cols // 2 + 1))
        after = tuple(str(x) for x in rng.choice(names, size=min(len(names), int(rng.integers(0, 2))), replace=False))
        jobs.append(Job(f"j{i}", k=k, n=n, m=int(rng.integers(1, 3000)),
                        input=f"in{i}" if rng.random() < 0.5 else None, after=after))
        names.append(f"j{i}")
    return jobs


def test_every_random_plan_passes_the_check_and_covers_all_the_work():
    rng = np.random.default_rng(12)
    for trial in range(400):
        base = Target("rand", cores=int(rng.integers(1, 5)), rows=int(rng.choice([32, 64, 128])),
                      cols=int(rng.choice([32, 64, 128])), acc_words=int(rng.choice([4096, 131_072])))
        t = base if rng.random() < 0.5 else being_tested(int(rng.choice([8, 16, 32])), int(rng.integers(2, 9)), base)
        jobs = _random_jobs(rng, t)
        p = plan(jobs, t)                                        # raises if the check refuses a plan
        done = {}
        for s in p.steps:
            for jn, c in s.parts:
                done[jn] = done.get(jn, 0) + s.k * c * s.m
        assert done == {j.name: j.k * j.n * j.m for j in jobs}, trial
        level = {s.piece.split("#")[0]: s.launch for s in p.steps}
        for j in jobs:
            for d in j.after:
                mine = min(s.launch for s in p.steps if any(jn == j.name for jn, _ in s.parts))
                theirs = max(s.launch for s in p.steps if any(jn == d for jn, _ in s.parts))
                assert mine > theirs, (trial, j.name, d)
        for li, cyc in enumerate(p.launch_cycles):           # time never overlaps on a rectangle or a core
            st = [s for s in p.steps if s.launch == li]
            assert cyc == max((s.end for s in st), default=0)
            by_rect = {}
            for s in st:
                by_rect.setdefault((s.core, s.phase, s.rect if not t.one_engine else None), []).append(s)
            for (c, ph, r), ss in by_rect.items():
                if r is None:
                    assert len({(s.start, s.end) for s in ss}) == 1   # one engine: a phase runs together
                else:
                    ss = sorted(ss, key=lambda s: s.start)
                    assert all(a.end <= b.start for a, b in zip(ss, ss[1:]))
            phases = {}
            for s in st:
                lo, hi = phases.get((s.core, s.phase), (s.start, s.end))
                phases[(s.core, s.phase)] = (min(lo, s.start), max(hi, s.end))
            for c in {s.core for s in st}:
                spans = sorted(v for (cc, _), v in phases.items() if cc == c)
                assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
