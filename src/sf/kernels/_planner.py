"""Planner v0: place matmul jobs on a target's cores, following Alosh's rules (11 Dec 2026).

The rules, whatever the hardware:
1. Big dense layers get full tiles, with as many tokens per tile as the accumulators allow.
2. Jobs that read the same input are packed side by side as column splits.
3. Small independent jobs are packed as rectangles on separate rows and columns, sized to the grid the
   target offers (block-diagonal packing on today's one-engine core).
4. Where the target has independent rectangles, each one refills and drains on its own static schedule:
   a finished rectangle reloads with the next job while the others still stream.
5. Across cores, work is spread out; a job that needs another job's result goes in a later launch
   (no signalling between cores on v4.10).

Every hardware number comes from the ``Target``.  Cycles are a model, not a measurement: a weight tile
with M tokens costs ``M + clear - 1`` (see ``_target.py``); the first weight load of a launch is not
counted.  Every plan goes through the placement check before it is returned.

Not modelled yet: how accumulators are shared between independent rectangles (each piece is allowed the
core's whole pool), rectangles sharing lines when a target allows it (v0 always places them
diagonally), and splitting a job's inputs (k) across cores, which would need a reduction step.

    from sf.kernels._planner import Job, plan
    from sf.kernels._target import V410_2NM
    p = plan([Job("q", k=768, n=64, m=512, input="x"), Job("k", k=768, n=64, m=512, input="x"),
              Job("ffn", k=768, n=3072, m=512, after=("q",))], V410_2NM)
    print(p)          # launches, cores, cycles, chip use
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ._placement import Placement, check
from ._target import Target


class SFPlanError(ValueError):
    """Jobs the planner cannot place as given (bad sizes, unknown or circular dependencies)."""


@dataclass(frozen=True)
class Job:
    """One matmul: ``m`` tokens, each with ``k`` inputs, giving ``n`` outputs."""
    name: str
    k: int
    n: int
    m: int
    input: str | None = None   # jobs naming the same input read the same activations (column splits)
    after: tuple = ()          # names of jobs whose results this one needs

    def __post_init__(self):
        for w in ("k", "n", "m"):
            if int(getattr(self, w)) < 1:
                raise SFPlanError(f"job {self.name!r}: {w} must be at least 1")
        after = (self.after,) if isinstance(self.after, str) else tuple(self.after)
        object.__setattr__(self, "after", after)


@dataclass(frozen=True)
class Step:
    """One piece of work in the plan's timeline."""
    launch: int
    core: int
    phase: int
    kind: str           # "full tiles", "packed" (one engine) or "rectangle" (independent rectangles)
    piece: str
    rect: tuple         # (row, col, rows, cols) on the core
    parts: tuple        # ((job name, columns), ...) side by side
    k: int              # inputs per token
    m: int              # tokens covered
    tiles: int          # weight tiles run
    tokens_per_tile: int
    start: int
    end: int

    @property
    def macs(self) -> int:
        return self.k * self.m * sum(c for _, c in self.parts)


@dataclass
class Plan:
    target: Target
    jobs: tuple
    steps: list
    launch_cycles: list
    reports: list       # the placement check's report for each launch

    @property
    def cycles(self) -> int:
        return sum(self.launch_cycles)

    @property
    def macs(self) -> int:
        return sum(j.k * j.n * j.m for j in self.jobs)

    @property
    def chip_use(self) -> float:
        """Share of all the chip's multipliers doing useful work over the whole plan (the model)."""
        return self.macs / (self.cycles * self.target.cells) if self.cycles else 0.0

    def __str__(self) -> str:
        lines = [f"plan on {self.target.name}: {len(self.jobs)} jobs, {len(self.launch_cycles)} launches, "
                 f"{self.cycles:,} cycles (model), chip use {100 * self.chip_use:.2f}%"]
        for li, cyc in enumerate(self.launch_cycles):
            st = [s for s in self.steps if s.launch == li]
            lines.append(f"  launch {li}: {cyc:,} cycles on {len({s.core for s in st})} cores")
            for s in st[:12]:
                r0, c0, rr, cc = s.rect
                lines.append(f"    core {s.core}, phase {s.phase}, {s.kind}: {s.piece} "
                             f"({rr} x {cc} at {r0},{c0}): {s.tiles} tiles, {s.tokens_per_tile} tokens per "
                             f"tile, cycles {s.start:,}..{s.end:,}")
            if len(st) > 12:
                lines.append(f"    ... and {len(st) - 12} more steps")
        return "\n".join(lines)


# ---------------------------------------------------------------- internals

@dataclass
class _Piece:
    name: str
    parts: list         # [(job name, columns)]
    k: int
    m: int
    input: str | None
    big: bool

    @property
    def n(self) -> int:
        return sum(c for _, c in self.parts)


@dataclass
class _Rect:
    row: int
    col: int
    rows: int
    cols: int
    free_at: int


@dataclass
class _Phase:
    start: int
    end: int
    open_rects: bool                      # an independent-rectangle phase that can still take work
    rects: list = field(default_factory=list)


def _passes(m: int, m_max: int | None) -> list:
    if m_max is None or m <= m_max:
        return [m]
    full, rest = divmod(m, m_max)
    return [m_max] * full + ([rest] if rest else [])


def _launch_levels(jobs) -> dict:
    by = {j.name: j for j in jobs}
    level, state = {}, {}

    def visit(name, path):
        if state.get(name) == "done":
            return level[name]
        if state.get(name) == "busy":
            raise SFPlanError("circular dependency: " + " -> ".join(path + [name]))
        state[name] = "busy"
        lv = 0
        for d in by[name].after:
            if d not in by:
                raise SFPlanError(f"job {name!r} waits for {d!r}, which is not in the plan")
            lv = max(lv, visit(d, path + [name]) + 1)
        state[name], level[name] = "done", lv
        return lv

    for j in jobs:
        visit(j.name, [])
    return level


def _pieces(jobs, t: Target) -> list:
    """Rule 2 (column splits) first, then rule 1: a group that uses every row or every column of a core
    (or more) is a big layer, cut into full-width stripes; anything smaller is packable (rule 3)."""
    groups, order = {}, []
    for j in jobs:
        key = ("in", j.input) if j.input is not None else ("job", j.name)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(j)
    out = []
    for key in order:
        js = groups[key]
        for j in js[1:]:
            if (j.k, j.m) != (js[0].k, js[0].m):
                raise SFPlanError(f"jobs {js[0].name!r} and {j.name!r} both read input {j.input!r} but have "
                                  f"different k or m ({js[0].k}, {js[0].m} vs {j.k}, {j.m})")
        name = "+".join(j.name for j in js)
        k, m, n = js[0].k, js[0].m, sum(j.n for j in js)
        if k < t.rows and n < t.cols:          # room left for another job: packable
            out.append(_Piece(name, [(j.name, j.n) for j in js], k, m, js[0].input, False))
            continue
        cols = [(j.name, c) for j in js for c in [j.n]]       # cut the side-by-side columns into stripes
        stripes, cur, room = [], [], t.cols
        for jn, c in cols:
            while c:
                take = min(c, room)
                cur.append((jn, take))
                c, room = c - take, room - take
                if room == 0:
                    stripes.append(cur)
                    cur, room = [], t.cols
        if cur:
            stripes.append(cur)
        for si, parts in enumerate(stripes):
            merged = []
            for jn, c in parts:
                if merged and merged[-1][0] == jn:
                    merged[-1] = (jn, merged[-1][1] + c)
                else:
                    merged.append((jn, c))
            out.append(_Piece(f"{name}#{si}" if len(stripes) > 1 else name, merged, k, m, js[0].input, True))
    return out


def _cost(t: Target, m: int, rows: int, cols: int, cols_used: int, ktiles: int = 1):
    ps = _passes(m, t.max_tokens(cols_used))
    return sum(ktiles * t.tile_cycles(p, rows, cols) for p in ps), ktiles * len(ps), ps[0]


def _plan_launch(li: int, jobs, t: Target, steps: list):
    cores = [{"end": 0, "phases": []} for _ in range(t.cores)]
    pieces = _pieces(jobs, t)
    whole = []          # (cost, kind, payload): items that take a whole core for their time

    for p in [p for p in pieces if p.big]:                 # rule 1: full tiles, most tokens per tile
        rr = min(p.k, t.rows) if t.one_engine else t.round_up(min(p.k, t.rows))
        cc = p.n if t.one_engine else t.round_up(p.n)
        ktiles = -(-p.k // t.rows)
        cost, tiles, tpt = _cost(t, p.m, rr, cc, p.n, ktiles)
        whole.append((cost, "full tiles", [(p, (0, 0, rr, cc), tiles, tpt)]))

    small = [p for p in pieces if not p.big]
    if t.one_engine:                                         # rule 3 on one engine: block-diagonal packs
        packs = []
        for p in sorted(small, key=lambda q: (-q.m, -q.k * q.n, q.name)):
            for pk in packs:
                if (pk["rows"] + p.k <= t.rows and pk["cols"] + p.n <= t.cols
                        and (t.block_diagonal or pk["items"][0].input == p.input is not None)):
                    pk["items"].append(p)
                    pk["rows"] += p.k
                    pk["cols"] += p.n
                    break
            else:
                packs.append({"items": [p], "rows": p.k, "cols": p.n})
        for pk in packs:
            m = max(p.m for p in pk["items"])
            cost, tiles, tpt = _cost(t, m, t.rows, t.cols, pk["cols"])
            placed, r0, c0 = [], 0, 0
            for p in pk["items"]:
                placed.append((p, (r0, c0, p.k, p.n), tiles, min(p.m, tpt)))
                r0, c0 = r0 + p.k, c0 + p.n
            whole.append((cost, "packed", placed))

    for cost, kind, placed in sorted(whole, key=lambda w: (-w[0], w[2][0][0].name)):   # rule 5: spread
        ci = min(range(t.cores), key=lambda c: (cores[c]["end"], c))
        core = cores[ci]
        start = core["end"]
        core["phases"].append(_Phase(start, start + cost, False))
        core["end"] = start + cost
        for p, rect, tiles, tpt in placed:
            steps.append(Step(li, ci, len(core["phases"]) - 1, kind, p.name, rect, tuple(p.parts), p.k, p.m,
                              tiles, tpt, start, start + cost))

    if not t.one_engine:                                     # rules 3 and 4 on independent rectangles
        def own(p):
            pr, pc = t.round_up(p.k), t.round_up(p.n)
            return pr, pc, _cost(t, p.m, pr, pc, p.n)

        for p in sorted(small, key=lambda q: (-own(q)[2][0], q.name)):
            pr, pc, (pcost, ptiles, ptpt) = own(p)
            best = None
            for ci, core in enumerate(cores):
                ph = core["phases"][-1] if core["phases"] and core["phases"][-1].open_rects else None
                if ph is not None:
                    if (len(ph.rects) < t.max_rects and sum(r.rows for r in ph.rects) + pr <= t.rows
                            and sum(r.cols for r in ph.rects) + pc <= t.cols):
                        cand = (ph.start + pcost, 0, ci, ("new rect", None))
                        best = min(best, cand) if best else cand
                    for ri, r in enumerate(ph.rects):
                        if r.rows >= pr and r.cols >= pc:
                            c2 = _cost(t, p.m, r.rows, r.cols, p.n)
                            cand = (r.free_at + c2[0], 1, ci, ("reuse", ri))
                            best = min(best, cand) if best else cand
                cand = (core["end"] + pcost, 2, ci, ("new phase", None))
                best = min(best, cand) if best else cand
            finish, _, ci, (how, ri) = best
            core = cores[ci]
            if how == "new phase":
                core["phases"].append(_Phase(core["end"], core["end"], True))
            ph = core["phases"][-1]
            if how == "reuse":
                r = ph.rects[ri]
                cost, tiles, tpt = _cost(t, p.m, r.rows, r.cols, p.n)
            else:
                r = _Rect(sum(x.rows for x in ph.rects), sum(x.cols for x in ph.rects), pr, pc, ph.start)
                ph.rects.append(r)
                cost, tiles, tpt = pcost, ptiles, ptpt
            start = r.free_at
            r.free_at = start + cost
            ph.end = max(ph.end, r.free_at)
            core["end"] = max(core["end"], ph.end)
            steps.append(Step(li, ci, len(core["phases"]) - 1, "rectangle", p.name, (r.row, r.col, r.rows, r.cols),
                              tuple(p.parts), p.k, p.m, tiles, tpt, start, start + cost))

    pl = Placement(t)                                        # every plan goes through the check
    for s in steps:
        if s.launch != li:
            continue
        r0, c0, rr, cc = s.rect
        if t.one_engine:
            col = c0
            for jn, c in s.parts:
                pl.add(f"{s.piece}/{jn}", core=s.core, turn=s.phase, row=r0, col=col, rows=rr, cols=c,
                       input=next(j.input for j in jobs if j.name == jn), cycles=s.end - s.start)
                col += c
        else:
            name = f"rect {s.core}.{s.phase}.{r0}.{c0}"
            if not any(b.name == name for b in pl.blocks):
                pl.add(name, core=s.core, turn=s.phase, row=r0, col=c0, rows=rr, cols=cc)
    return max((c["end"] for c in cores), default=0), check(pl)


def plan(jobs, target: Target) -> Plan:
    """Place ``jobs`` on ``target``.  Raises ``SFPlanError`` for bad input; the result has passed the
    placement check."""
    jobs = tuple(jobs)
    names = [j.name for j in jobs]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise SFPlanError(f"job names used twice: {', '.join(dup)}")
    level = _launch_levels(jobs)
    steps, launch_cycles, reports = [], [], []
    for li in range(max(level.values(), default=-1) + 1):
        cyc, rep = _plan_launch(li, [j for j in jobs if level[j.name] == li], target, steps)
        launch_cycles.append(cyc)
        reports.append(rep)
    return Plan(target, jobs, steps, launch_cycles, reports)
