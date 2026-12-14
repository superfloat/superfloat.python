"""A whole launch on the die: one START, one DONE, each core's flags and one ORed status.

Alosh, 11 Dec 2026 (approved): "One global START for all MXUs, and one global DONE when all have
finished.  Each MXU's flags (err, clip, winit, div, S) stay readable separately, and are also ORed into
one launch status."  Also from his answers (9 Dec, 12 to 14; 11 Dec, 3 and 4): cores cannot signal each
other on v4.10, so a result one core needs from another waits for the next launch; two cores writing one
word, or one core reading a word another writes, in the same launch is refused; the chip has no check for
either, so the proof happens here, before START.

A launch is a static table built ahead of time: core -> the work it runs in this launch.  Each piece of
work (a ``Task``) names a program that already exists (from the compiler or Alosh's library: no chip
program is written here), its block and turn on the core, its arguments, the words it reads and writes,
and how long it runs.

    from sf.kernels._launch import Launch
    from sf.kernels._target import V410_2NM
    L = Launch(V410_2NM, memory="v4.10")
    L.core(0, "gemm_tile", block=(0, 0, 64, 64), cycles=407,
           reads=[(0x0100, 512, "x")], writes=[(0x8000, 64, "y0")])
    L.core(1, "gemm_tile", block=(0, 0, 64, 64), cycles=380,
           reads=[(0x0100, 512, "x")], writes=[(0x8040, 64, "y1")])
    print(L.check())        # the placement (Sudoku) check and the race check, before START
    st = L.run()            # START ... DONE: each core's flags and the ORed launch status
    print(st)

Timing.  START reaches every listed core on the same cycle.  On a core, the turns run one after another;
the tasks of one turn start together, a task on the same block as an earlier one in that turn (a refill)
starts when it is free, and a task that gives its own ``start`` keeps it (the planner's schedule).  DONE
comes when the last core has finished.  Launch time = the slowest core + ``Target.launch_overhead``
(START to the first instruction, plus reading the status at DONE).  That overhead is not measured yet:
while it is ``None`` the time leaves it out and the report says so.  The cycles come from the runner: by
default the ones the table gives (the planner's model); a simulator or the board plugs in the same way,
as ``runner(core, tasks) -> CoreResult``.

Status.  After DONE the driver reads each core's status word once (STAT with f = 0, v4.10 reference:
{err[15], out_cnt[14:10], in_cnt[9:5], clip[4], winit[3], div[2], any S[1], any R[0]}) and ORs the flags
into the launch status.  The flags are sticky until the next START, so one read at DONE sees everything.
What the driver does with each is our proposal, to confirm with Alosh:

    err    a MACQ / WLQ with nothing ready, or a push into a full FIFO: the program misbehaved -> refuse
    winit  a MAC on weights that were never loaded (suppressed, ACC unchanged): wrong results  -> refuse
    div    a division by zero (the value follows the chip's rule)                            -> report
    clip   an output saturated                                                               -> report
    S      a POPX redo still ended at the maximum                       -> recompute on the host
    R      a POPX redo happened (exact and free, inside the instruction)                     -> information

"Refuse" raises ``SFLaunchError`` after DONE naming each core and flag (the status is on the error as
``.status``); ``strict=False`` returns the status instead.

A plan from the planner becomes one launch per launch level (``launches_from_plan``) and ``run_plan`` runs
them in order: a job that needs another job's result is always in a later launch, because the launch
boundary is the only sync on v4.10.  Planner steps carry no addresses yet, so their race check has nothing
to compare until memory is allocated; the check's report says so.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .._errors import SFLaunchError
from . import _placement, _races
from ._target import Target

FLAG_NAMES = ("err", "clip", "winit", "div", "S", "R")
STAT_BITS = {"err": 15, "clip": 4, "winit": 3, "div": 2, "S": 1, "R": 0}     # STAT f=0 (v4.10 reference)
REFUSE = ("err", "winit")       # the results cannot be trusted
REPORT = ("clip", "div")        # numeric events: the results stand, the status says where
HOST = ("S",)                   # those outputs are recomputed on the host
MEANING = {
    "err": "a MACQ / WLQ with nothing ready, or a push into a full FIFO",
    "clip": "an output saturated",
    "winit": "a MAC on weights that were never loaded",
    "div": "a division by zero",
    "S": "a POPX redo still ended at the maximum",
    "R": "a POPX redo happened",
}


@dataclass(frozen=True)
class Flags:
    """One core's sticky flags, or several ORed together (``a | b``)."""
    err: bool = False
    clip: bool = False
    winit: bool = False
    div: bool = False
    S: bool = False
    R: bool = False

    @classmethod
    def from_stat(cls, word: int) -> "Flags":
        """Read STAT's f=0 word: {err[15], out_cnt[14:10], in_cnt[9:5], clip[4], winit[3], div[2], S[1], R[0]}."""
        w = int(word)
        if not 0 <= w < 1 << 16:
            raise ValueError(f"STAT word {word!r} is not a 16-bit word")
        return cls(**{n: bool(w >> b & 1) for n, b in STAT_BITS.items()})

    def to_stat(self, out_cnt: int = 0, in_cnt: int = 0) -> int:
        """The STAT f=0 word these flags read as (the FIFO counts are 5-bit fields)."""
        for what, v in (("out_cnt", out_cnt), ("in_cnt", in_cnt)):
            if not 0 <= int(v) < 32:
                raise ValueError(f"{what} = {v} does not fit STAT's 5-bit field")
        w = int(out_cnt) << 10 | int(in_cnt) << 5
        return w | sum(1 << b for n, b in STAT_BITS.items() if getattr(self, n))

    def __or__(self, other: "Flags") -> "Flags":
        return Flags(**{n: getattr(self, n) or getattr(other, n) for n in FLAG_NAMES})

    @property
    def raised(self) -> tuple:
        return tuple(n for n in FLAG_NAMES if getattr(self, n))

    @property
    def any(self) -> bool:
        return bool(self.raised)

    def __str__(self) -> str:
        return ", ".join(self.raised) or "clean"


CLEAN = Flags()


@dataclass(frozen=True)
class Task:
    """One piece of work in a launch table."""
    core: int
    program: str                 # a program that already exists (compiler output or Alosh's library)
    turn: int = 0
    block: tuple | None = None   # (row, col, rows, cols) on the core; None: the whole core
    cycles: int | None = None    # how long it runs (the planner's model); None: the runner measures it
    start: int | None = None     # its start cycle after START, when the plan fixes it
    args: dict = field(default_factory=dict, compare=False)
    reads: tuple = ()            # ((start, words, label), ...)
    writes: tuple = ()
    scratch: tuple = ()
    input: str | None = None     # tasks naming the same input may share rows (column splits)
    name: str = ""


@dataclass(frozen=True)
class CoreResult:
    """What a runner reports for one core at DONE."""
    cycles: int                  # cycles from START to this core's last instruction
    flags: Flags = CLEAN


def _block(t: Task, target: Target) -> tuple:
    return tuple(int(v) for v in t.block) if t.block is not None else (0, 0, target.rows, target.cols)


def schedule(tasks, target: Target) -> list:
    """(task, start, end) for one core's tasks, by the timing rule in the module notes."""
    out, t0 = [], 0
    for turn in sorted({t.turn for t in tasks}):
        free, end = {}, t0
        for t in [t for t in tasks if t.turn == turn]:
            if t.cycles is None:
                raise SFLaunchError(f"{t.name or t.program} on core {t.core} gives no cycles; pass a runner "
                                    f"that measures them (a simulator or the board)")
            key = _block(t, target)
            s = int(t.start) if t.start is not None else free.get(key, t0)
            e = s + int(t.cycles)
            free[key] = e
            end = max(end, e)
            out.append((t, s, e))
        t0 = end
    return out


def model_runner(target: Target):
    """The default runner: every core's time from the cycles in the table; no flags (the model has none)."""
    def run(core: int, tasks: list) -> CoreResult:
        return CoreResult(max((e for _, _, e in schedule(tasks, target)), default=0))
    return run


@dataclass
class LaunchCheck:
    """What the checks before START covered."""
    placement: _placement.Report
    races: _races.Proof
    cores: int
    tasks: int
    ranges: int

    def __str__(self) -> str:
        race = (str(self.races) if self.ranges else
                "race check: no memory ranges listed, nothing to compare yet (addresses not allocated)")
        return (f"checks passed before START: {self.tasks} tasks on {self.cores} cores; placement ok "
                f"({len(self.placement.blocks)} blocks); {race}")


@dataclass
class LaunchStatus:
    """A launch after DONE: each core's time and flags, and the ORed launch status."""
    index: int
    target: Target
    cores: dict                  # core -> CoreResult
    check: LaunchCheck

    @property
    def core_cycles(self) -> int:
        """START to the last core's last instruction."""
        return max((r.cycles for r in self.cores.values()), default=0)

    @property
    def slowest(self) -> int | None:
        return max(sorted(self.cores), key=lambda c: self.cores[c].cycles) if self.cores else None

    @property
    def overhead(self) -> int | None:
        return self.target.launch_overhead

    @property
    def overhead_counted(self) -> bool:
        return self.target.launch_overhead is not None

    @property
    def cycles(self) -> int:
        """Launch time: the slowest core plus START / DONE overhead (left out while it is not measured)."""
        return self.core_cycles + (self.target.launch_overhead or 0)

    @property
    def flags(self) -> Flags:
        """The launch status: every core's flags ORed."""
        out = CLEAN
        for r in self.cores.values():
            out = out | r.flags
        return out

    def where(self, flag: str) -> list:
        """The cores that raised ``flag``."""
        if flag not in FLAG_NAMES:
            raise ValueError(f"unknown flag {flag!r}: one of {', '.join(FLAG_NAMES)}")
        return sorted(c for c, r in self.cores.items() if getattr(r.flags, flag))

    @property
    def refused(self) -> dict:
        """core -> the flags that make its results untrustworthy (err, winit)."""
        return {c: [f for f in REFUSE if getattr(r.flags, f)] for c, r in sorted(self.cores.items())
                if any(getattr(r.flags, f) for f in REFUSE)}

    @property
    def host_redo(self) -> list:
        """Cores whose S flag sends outputs back to the host."""
        return self.where("S")

    @property
    def ok(self) -> bool:
        return not self.refused

    def __str__(self) -> str:
        oh = (f" + {self.overhead:,} START / DONE" if self.overhead_counted else
              " (START / DONE overhead not measured, not counted)")
        lines = [f"launch {self.index}: START on {len(self.cores)} cores, DONE after {self.core_cycles:,} cycles "
                 f"(slowest: core {self.slowest}){oh}",
                 f"  launch status (ORed): {self.flags}"]
        for f in FLAG_NAMES:
            cs = self.where(f)
            if cs:
                what = ("refused" if f in REFUSE else "recompute on the host" if f in HOST else
                        "reported" if f in REPORT else "information")
                lines.append(f"  {f} on core{'s' if len(cs) > 1 else ''} {', '.join(map(str, cs[:12]))}"
                             f"{' ...' if len(cs) > 12 else ''}: {MEANING[f]} ({what})")
        return "\n".join(lines)


class Launch:
    """One launch's static table: which core runs what, where, and what it reads and writes."""

    def __init__(self, target: Target, memory="v4.10", index: int = 0) -> None:
        self.target = target
        self.memory = memory              # a name in _races.MAPS or a MemoryMap
        self.index = int(index)
        self.tasks: list = []

    def core(self, core: int, program: str, *, turn: int = 0, block=None, cycles: int | None = None,
             start: int | None = None, args: dict | None = None, reads=(), writes=(), scratch=(),
             input: str | None = None, name: str | None = None) -> "Launch":
        """Add one task to the table (chainable)."""
        def ranges(rs, what):
            out = []
            for r in rs:
                r = tuple(r)
                if len(r) not in (2, 3):
                    raise ValueError(f"{what} range {r!r}: give (start, words) or (start, words, label)")
                out.append((int(r[0]), int(r[1]), str(r[2]) if len(r) == 3 else ""))
            return tuple(out)
        if block is not None and len(tuple(block)) != 4:
            raise ValueError(f"block {block!r}: give (row, col, rows, cols)")
        if cycles is not None and int(cycles) < 0:
            raise ValueError(f"cycles = {cycles}: must be 0 or more")
        if start is not None and int(start) < 0:
            raise ValueError(f"start = {start}: must be 0 or more")
        i = len(self.tasks)
        self.tasks.append(Task(int(core), str(program), int(turn), None if block is None else tuple(block),
                               None if cycles is None else int(cycles), None if start is None else int(start),
                               dict(args or {}), ranges(reads, "read"), ranges(writes, "write"),
                               ranges(scratch, "scratch"), None if input is None else str(input),
                               name or f"{program} (core {core}, turn {turn}, task {i})"))
        return self

    def by_core(self) -> dict:
        out: dict = {}
        for t in self.tasks:
            out.setdefault(t.core, []).append(t)
        return dict(sorted(out.items()))

    def check(self) -> LaunchCheck:
        """The placement (Sudoku) check and the race check.  Raises ``SFPlacementError``,
        ``SFRaceError`` or ``SFLaunchError``; returns what was covered."""
        if not self.tasks:
            raise SFLaunchError(f"launch {self.index} has no tasks: nothing to START")
        pl = _placement.Placement(self.target)
        seen = set()
        for t in self.tasks:
            key = (t.core, t.turn, _block(t, self.target))
            if key in seen:            # the same block again in the same turn: a refill, run in order
                continue
            seen.add(key)
            r0, c0, rr, cc = key[2]
            pl.add(t.name, core=t.core, turn=t.turn, row=r0, col=c0, rows=rr, cols=cc, input=t.input,
                   cycles=t.cycles or 0)
        report = _placement.check(pl)
        rp = _races.LaunchPlan()
        for t in self.tasks:
            unit = f"core {t.core}"     # one core runs its program in order: one unit
            for s, w, lab in t.reads:
                rp.read(unit, s, w, lab)
            for s, w, lab in t.writes:
                rp.write(unit, s, w, lab)
            for s, w, lab in t.scratch:
                rp.scratch(unit, s, w, lab)
        proof = _races.check(rp, self.memory)
        return LaunchCheck(report, proof, len(self.by_core()), len(self.tasks), len(rp.accesses))

    def run(self, runner=None, *, strict: bool = True) -> LaunchStatus:
        """Check, then START every listed core together, DONE when the last finishes, read each core's
        flags once.  Nothing runs if a check fails.  ``strict``: raise ``SFLaunchError`` when a core
        raised err or winit (its results cannot be trusted)."""
        chk = self.check()
        run_core = runner or model_runner(self.target)
        results = {}
        for c, ts in self.by_core().items():
            r = run_core(c, sorted(ts, key=lambda t: (t.turn, t.start or 0)))
            if not isinstance(r, CoreResult):
                raise TypeError(f"the runner returned {type(r).__name__} for core {c}; it must return CoreResult")
            if int(r.cycles) < 0:
                raise SFLaunchError(f"the runner says core {c} took {r.cycles} cycles")
            results[c] = r
        st = LaunchStatus(self.index, self.target, results, chk)
        if strict and st.refused:
            bits = [f"core {c}: {', '.join(f'{f} ({MEANING[f]})' for f in fs)}" for c, fs in st.refused.items()]
            err = SFLaunchError(f"launch {self.index}: results refused after DONE; nothing from this launch "
                                f"is used.\n  " + "\n  ".join(bits[:20]) + ("\n  ..." if len(bits) > 20 else ""))
            err.status = st
            raise err
        return st


def launches_from_plan(plan, memory="v4.10", program: str = "matmul") -> list:
    """One ``Launch`` per launch level of a planner ``Plan``.  ``program`` names the library program
    each step calls (the table only names it).  Steps keep the planner's start cycles."""
    jobs = {j.name: j for j in plan.jobs}
    out = []
    for li in range(len(plan.launch_cycles)):
        L = Launch(plan.target, memory, index=li)
        for s in [s for s in plan.steps if s.launch == li]:
            inputs = {jobs[jn].input for jn, _ in s.parts}
            L.core(s.core, program, turn=s.phase, block=s.rect, cycles=s.end - s.start, start=s.start,
                   args={"piece": s.piece, "parts": s.parts, "k": s.k, "m": s.m, "tiles": s.tiles,
                         "tokens_per_tile": s.tokens_per_tile, "kind": s.kind},
                   input=inputs.pop() if len(inputs) == 1 else None,
                   name=f"{s.piece} (core {s.core}, turn {s.phase}, from cycle {s.start})")
        out.append(L)
    return out


@dataclass
class PlanRun:
    """A whole plan run launch by launch."""
    target: Target
    launches: list               # [LaunchStatus], in order

    @property
    def cycles(self) -> int:
        return sum(st.cycles for st in self.launches)

    @property
    def core_cycles(self) -> int:
        return sum(st.core_cycles for st in self.launches)

    @property
    def overhead_counted(self) -> bool:
        return self.target.launch_overhead is not None

    @property
    def flags(self) -> Flags:
        out = CLEAN
        for st in self.launches:
            out = out | st.flags
        return out

    @property
    def host_redo(self) -> list:
        """(launch, core) pairs whose S flag sends outputs back to the host."""
        return [(st.index, c) for st in self.launches for c in st.host_redo]

    def __str__(self) -> str:
        oh = (f"{len(self.launches)} x {self.target.launch_overhead:,} START / DONE included"
              if self.overhead_counted else "START / DONE overhead not measured, not counted")
        return "\n".join([f"{len(self.launches)} launches on {self.target.name}: {self.cycles:,} cycles ({oh}); "
                          f"status over the whole run: {self.flags}"] + [str(st) for st in self.launches])


def run_plan(plan, runner=None, *, memory="v4.10", strict: bool = True, program: str = "matmul") -> PlanRun:
    """Run every launch of a planner ``Plan`` in order (each checked before its START)."""
    return PlanRun(plan.target, [L.run(runner, strict=strict)
                                 for L in launches_from_plan(plan, memory, program)])
