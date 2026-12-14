"""A whole launch on the die (sf.kernels._launch): one START, one DONE, each core's flags and the ORed
launch status (Alosh, 11 Dec 2026, approved).  The checks run before START; nothing runs if one fails.
Cycle figures come from the table (the planner's model) unless a runner measures them.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sf._errors import SFLaunchError
from sf.kernels._launch import (CLEAN, FLAG_NAMES, CoreResult, Flags, Launch, launches_from_plan,
                                run_plan, schedule)
from sf.kernels._placement import SFPlacementError
from sf.kernels._planner import Job, plan
from sf.kernels._races import SFRaceError
from sf.kernels._target import V410_2NM, Target, being_tested

RECTS = being_tested(32, 8)


def _flags_runner(flags_by_core, cycles=100):
    def run(core, tasks):
        return CoreResult(cycles, flags_by_core.get(core, CLEAN))
    return run


# the status word

def test_stat_word_bits_match_the_v410_reference():
    assert Flags.from_stat(1 << 15) == Flags(err=True)
    assert Flags.from_stat(0b11111) == Flags(clip=True, winit=True, div=True, S=True, R=True)
    assert Flags.from_stat(0b11111 << 5 | 0b11111 << 10) == CLEAN          # the FIFO counts are not flags
    assert Flags(clip=True, S=True).to_stat(out_cnt=3, in_cnt=7) == 3 << 10 | 7 << 5 | 1 << 4 | 1 << 1
    for v in range(64):                                                      # every combination round-trips
        f = Flags(**{n: bool(v >> i & 1) for i, n in enumerate(FLAG_NAMES)})
        assert Flags.from_stat(f.to_stat()) == f
    with pytest.raises(ValueError):
        Flags.from_stat(1 << 16)
    with pytest.raises(ValueError):
        Flags().to_stat(out_cnt=32)


def test_flags_or_flag_by_flag():
    rng = np.random.default_rng(3)
    for _ in range(200):
        a, b = (Flags(**{n: bool(rng.random() < 0.4) for n in FLAG_NAMES}) for _ in range(2))
        assert (a | b).raised == tuple(n for n in FLAG_NAMES if getattr(a, n) or getattr(b, n))
    assert str(CLEAN) == "clean" and str(Flags(err=True, S=True)) == "err, S"


# START and DONE

def test_every_core_starts_together_and_done_waits_for_the_slowest():
    L = Launch(V410_2NM)
    L.core(0, "gemm_tile", block=(0, 0, 64, 64), cycles=407)
    L.core(1, "gemm_tile", block=(0, 0, 64, 64), cycles=380)
    st = L.run()
    assert st.core_cycles == 407 and st.slowest == 0 and st.cycles == 407
    assert not st.overhead_counted and "not measured, not counted" in str(st)
    t = replace(V410_2NM, launch_overhead=50)
    L2 = Launch(t)
    L2.tasks = list(L.tasks)
    st2 = L2.run()
    assert st2.cycles == 457 and st2.overhead_counted and "+ 50 START / DONE" in str(st2)


def test_turns_run_in_order_and_a_refill_waits_for_its_block():
    L = Launch(RECTS)
    L.core(0, "a", turn=0, block=(0, 0, 32, 32), cycles=100)
    L.core(0, "b", turn=0, block=(32, 32, 32, 32), cycles=60)
    L.core(0, "a2", turn=0, block=(0, 0, 32, 32), cycles=50)      # refill of the first rectangle
    L.core(0, "c", turn=1, block=(0, 0, 128, 128), cycles=30)     # the next turn starts when turn 0 ends
    times = {t.program: (s, e) for t, s, e in schedule(L.tasks, RECTS)}
    assert times == {"a": (0, 100), "b": (0, 60), "a2": (100, 150), "c": (150, 180)}
    assert L.run().core_cycles == 180


def test_a_task_keeps_its_own_start_cycle():
    L = Launch(RECTS).core(0, "late", block=(0, 0, 32, 32), cycles=10, start=500)
    assert L.run().core_cycles == 510


def test_a_task_without_cycles_needs_a_runner_that_measures_it():
    L = Launch(V410_2NM).core(0, "gemm_tile")
    with pytest.raises(SFLaunchError, match="gives no cycles"):
        L.run()
    assert L.run(lambda c, ts: CoreResult(321)).core_cycles == 321


# the checks before START

def _recording_runner():
    calls = []

    def run(core, tasks):
        calls.append(core)
        return CoreResult(1)
    return run, calls


def test_two_cores_writing_one_word_are_refused_before_start():
    L = Launch(V410_2NM)
    L.core(0, "gemm_tile", cycles=10, writes=[(0x8000, 64, "y")])
    L.core(1, "gemm_tile", cycles=10, writes=[(0x803F, 8, "y")])
    run, calls = _recording_runner()
    with pytest.raises(SFRaceError, match="write / write race on 0x803F..0x803F"):
        L.run(run)
    assert calls == []                                            # nothing started


def test_reading_a_word_another_core_writes_is_refused():
    L = Launch(V410_2NM)
    L.core(0, "producer", cycles=10, writes=[(0x2000, 16, "h")])
    L.core(1, "consumer", cycles=10, reads=[(0x2008, 16, "h")])
    with pytest.raises(SFRaceError, match="read / write race"):
        L.check()


def test_a_core_may_reuse_its_own_words_across_its_tasks():
    L = Launch(V410_2NM)
    L.core(0, "first", turn=0, cycles=10, writes=[(0x2000, 16, "h")])
    L.core(0, "second", turn=1, cycles=10, reads=[(0x2000, 16, "h")], writes=[(0x3000, 16, "y")])
    chk = L.check()
    assert chk.ranges == 3 and chk.cores == 1 and L.run().core_cycles == 20


def test_a_placement_clash_is_refused_before_start():
    L = Launch(V410_2NM)
    L.core(0, "a", block=(0, 0, 64, 64), cycles=10, input="x")
    L.core(0, "b", block=(0, 32, 64, 64), cycles=10, input="y")  # same core, same turn, same cells
    run, calls = _recording_runner()
    with pytest.raises(SFPlacementError, match="overlap"):
        L.run(run)
    assert calls == []


def test_column_splits_on_one_engine_pass_and_cores_outside_the_chip_fail():
    L = Launch(V410_2NM)
    L.core(0, "q", block=(0, 0, 128, 64), cycles=10, input="x")
    L.core(0, "k", block=(0, 64, 128, 64), cycles=10, input="x")
    assert L.check().placement.busy[(0, 0)] == 1.0
    with pytest.raises(SFPlacementError, match="cores 0..127"):
        Launch(V410_2NM).core(128, "gemm_tile", cycles=1).check()


def test_an_empty_launch_and_bad_entries_are_refused():
    with pytest.raises(SFLaunchError, match="no tasks"):
        Launch(V410_2NM).run()
    with pytest.raises(ValueError):
        Launch(V410_2NM).core(0, "x", block=(0, 0, 8))
    with pytest.raises(ValueError):
        Launch(V410_2NM).core(0, "x", reads=[(1,)])
    with pytest.raises(ValueError):
        Launch(V410_2NM).core(0, "x", cycles=-1)
    with pytest.raises(ValueError):
        replace(V410_2NM, launch_overhead=-1)


# flags after DONE

def test_err_and_winit_refuse_the_results_naming_each_core():
    L = Launch(V410_2NM)
    for c in range(4):
        L.core(c, "gemm_tile", cycles=10)
    run = _flags_runner({1: Flags(err=True), 2: Flags(winit=True, clip=True)})
    with pytest.raises(SFLaunchError, match="results refused after DONE") as e:
        L.run(run)
    msg = str(e.value)
    assert "core 1: err" in msg and "core 2: winit (a MAC on weights that were never loaded)" in msg
    assert e.value.status.refused == {1: ["err"], 2: ["winit"]}
    st = L.run(run, strict=False)
    assert not st.ok and st.flags == Flags(err=True, winit=True, clip=True)


def test_clip_and_div_are_reported_and_s_goes_back_to_the_host():
    L = Launch(V410_2NM)
    for c in range(5):
        L.core(c, "gemm_tile", cycles=10)
    st = L.run(_flags_runner({0: Flags(clip=True), 3: Flags(div=True, R=True), 4: Flags(S=True, R=True)}))
    assert st.ok and st.where("clip") == [0] and st.where("div") == [3] and st.host_redo == [4]
    assert st.where("R") == [3, 4] and st.flags == Flags(clip=True, div=True, S=True, R=True)
    text = str(st)
    assert "launch status (ORed): clip, div, S, R" in text
    assert "S on core 4: a POPX redo still ended at the maximum (recompute on the host)" in text
    with pytest.raises(ValueError):
        st.where("sat")


def test_the_launch_status_is_every_cores_flags_ored():
    rng = np.random.default_rng(5)
    for _ in range(50):
        L = Launch(V410_2NM)
        flags = {}
        for c in range(int(rng.integers(1, 20))):
            L.core(c, "gemm_tile", cycles=int(rng.integers(1, 1000)))
            flags[c] = Flags(**{n: bool(rng.random() < 0.15) for n in FLAG_NAMES})
        st = L.run(_flags_runner(flags), strict=False)
        want = CLEAN
        for f in flags.values():
            want = want | f
        assert st.flags == want
        assert set(st.refused) == {c for c, f in flags.items() if f.err or f.winit}


def test_the_runner_must_answer_with_a_core_result():
    L = Launch(V410_2NM).core(0, "gemm_tile", cycles=10)
    with pytest.raises(TypeError, match="must return CoreResult"):
        L.run(lambda c, ts: 10)
    with pytest.raises(SFLaunchError, match="took -1 cycles"):
        L.run(lambda c, ts: CoreResult(-1))


# plans from the planner

def test_a_plan_runs_launch_by_launch_and_matches_the_planner_model():
    jobs = [Job("q", k=768, n=64, m=512, input="x"), Job("k", k=768, n=64, m=512, input="x"),
            Job("ffn", k=768, n=3072, m=512, after=("q",))]
    for t in (V410_2NM, RECTS):
        p = plan(jobs, t)
        ls = launches_from_plan(p)
        assert [L.index for L in ls] == [0, 1] and sum(len(L.tasks) for L in ls) == len(p.steps)
        r = run_plan(p)
        assert [st.core_cycles for st in r.launches] == p.launch_cycles and r.cycles == p.cycles
        assert r.flags == CLEAN and r.host_redo == [] and not r.overhead_counted
        r2 = run_plan(replace(p, target=replace(t, launch_overhead=200)))
        assert r2.cycles == p.cycles + 2 * 200
    chk = ls[0].check()
    assert chk.ranges == 0 and "nothing to compare yet" in str(chk)


def test_host_redo_is_listed_per_launch_and_core():
    p = plan([Job("a", k=128, n=128, m=256), Job("b", k=128, n=128, m=256, after=("a",))], V410_2NM)
    r = run_plan(p, lambda c, ts: CoreResult(5, Flags(S=True)))
    assert r.host_redo == [(0, 0), (1, 0)] and r.flags == Flags(S=True)
    assert str(r).startswith("2 launches on v4.10 core, 2 nm die: 10 cycles")


def _random_jobs(rng, t):
    jobs, names = [], []
    for i in range(int(rng.integers(1, 12))):
        if names and rng.random() < 0.3:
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


def test_every_random_plan_passes_the_launch_checks_and_keeps_its_cycles():
    rng = np.random.default_rng(21)
    for trial in range(300):
        base = Target("rand", cores=int(rng.integers(1, 5)), rows=int(rng.choice([32, 64, 128])),
                      cols=int(rng.choice([32, 64, 128])), acc_words=int(rng.choice([4096, 131_072])))
        t = base if rng.random() < 0.5 else being_tested(int(rng.choice([8, 16, 32])), int(rng.integers(2, 9)), base)
        p = plan(_random_jobs(rng, t), t)
        r = run_plan(p)                                          # raises if a launch check refuses
        assert [st.core_cycles for st in r.launches] == p.launch_cycles, trial
        assert sum(len(st.cores) for st in r.launches) == sum(
            len({s.core for s in p.steps if s.launch == li}) for li in range(len(p.launch_cycles))), trial
