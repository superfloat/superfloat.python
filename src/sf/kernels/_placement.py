"""Placement check: is this layout of work inside a chip's cores allowed?  (Alosh, 10 and 11 Dec 2026.)

Every number comes from a ``Target`` (``_target.py``).  The rules depend on the kind of core:

One engine (today's v4.10 core, ``max_rects == 1``): the whole array is one engine, and blocks in the
same core and turn run in it together.  Inputs flow along the rows and running totals down the columns,
so:
* two blocks may share rows only when they read the SAME input (column splitting, ``input=`` equal);
* two blocks may never share columns (their totals would mix);
* blocks with different inputs need their own rows and columns (block-diagonal packing).

Independent rectangles (the design being tested, ``max_rects > 1``): each block is one rectangle that
runs as its own engine.  Rectangles sit on the target's g x g grid, at most R per core and turn, may not
overlap, and may share a row or a column only if the target's line limits allow it.

Turns: blocks in different turns never clash (they run one after the other).  This module checks a
layout; the planner (``_planner.py``) chooses one.

    from sf.kernels._target import V410_2NM
    pl = Placement(V410_2NM)
    pl.add("q", core=0, turn=0, row=0, col=0,  rows=128, cols=32, input="x")
    pl.add("k", core=0, turn=0, row=0, col=32, rows=128, cols=32, input="x")   # column split: fine
    rep = check(pl)        # raises SFPlacementError when a rule is broken
    print(rep.map(0, 0))   # a small picture of core 0, turn 0
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .._errors import SFDeviceError
from ._target import Target


class SFPlacementError(SFDeviceError):
    """A layout that breaks the target's limits or the row / column rules."""


@dataclass(frozen=True)
class Block:
    name: str
    core: int
    turn: int
    row: int
    col: int
    rows: int
    cols: int
    input: str | None = None   # blocks that read the same input may share rows (one-engine targets)
    cycles: int = 0            # optional: how long it runs, to weight the busy figure across turns

    @property
    def row_end(self) -> int:
        return self.row + self.rows

    @property
    def col_end(self) -> int:
        return self.col + self.cols

    def __str__(self) -> str:
        return (f"{self.name} (core {self.core}, turn {self.turn}: rows {self.row}..{self.row_end - 1}, "
                f"cols {self.col}..{self.col_end - 1})")


@dataclass
class Placement:
    """Blocks of work placed on the cores of one target."""
    target: Target
    blocks: list = field(default_factory=list)

    def add(self, name, *, core: int, turn: int, row: int, col: int, rows: int, cols: int,
            input: str | None = None, cycles: int = 0) -> "Placement":
        self.blocks.append(Block(str(name), int(core), int(turn), int(row), int(col), int(rows), int(cols),
                                 None if input is None else str(input), int(cycles)))
        return self


@dataclass
class Report:
    """What a passing check found."""
    target: Target
    busy: dict          # (core, turn) -> share of that core's array its blocks cover
    overall: dict       # core -> busy over all its turns (weighted by cycles when every block gives them)
    chip_busy: dict     # turn -> share of the whole chip's cells in use in that turn
    blocks: list

    def map(self, core: int, turn: int, cell: int | None = None) -> str:
        """A text picture of one core in one turn: one character per cell x cell square.

        By default ``cell`` is chosen so the picture is at most 16 characters across.
        """
        t = self.target
        cell = cell or max(1, -(-max(t.rows, t.cols) // 16))
        nr, nc = -(-t.rows // cell), -(-t.cols // cell)
        grid = [["." for _ in range(nc)] for _ in range(nr)]
        for b in self.blocks:
            if b.core == core and b.turn == turn:
                ch = b.name[0]
                for r in range(b.row // cell, -(-b.row_end // cell)):
                    for c in range(b.col // cell, -(-b.col_end // cell)):
                        grid[r][c] = ch
        return "\n".join(" ".join(row) for row in grid)

    def __str__(self) -> str:
        lines = [f"placement ok on {self.target.name}: {len(self.blocks)} blocks"]
        for (c, t), f in sorted(self.busy.items()):
            lines.append(f"  core {c}, turn {t}: {100 * f:.1f}% of the core in use")
        for c, f in sorted(self.overall.items()):
            lines.append(f"  core {c}, all turns: {100 * f:.1f}%")
        for t, f in sorted(self.chip_busy.items()):
            lines.append(f"  whole chip, turn {t}: {100 * f:.2f}% of all cells in use")
        return "\n".join(lines)


def _overlap(a0, a1, b0, b1):
    return max(a0, b0) < min(a1, b1)


def _span(what, lo, hi):
    return f"{what} {lo}" if hi - lo == 1 else f"{what}s {lo}..{hi - 1}"


def _limit_problems(pl: Placement) -> list:
    t, problems = pl.target, []
    names = [b.name for b in pl.blocks]
    for n in sorted({n for n in names if names.count(n) > 1}):
        problems.append(f"the name {n!r} is used twice")
    for b in pl.blocks:
        if b.rows < 1 or b.cols < 1:
            problems.append(f"{b}: a block needs at least 1 row and 1 column")
        if b.row < 0 or b.col < 0 or b.row_end > t.rows or b.col_end > t.cols:
            problems.append(f"{b}: outside the core's {t.rows} x {t.cols} array on {t.name}")
        if b.turn < 0:
            problems.append(f"{b}: turn numbers start at 0")
        if not 0 <= b.core < t.cores:
            problems.append(f"{b}: {t.name} has cores 0..{t.cores - 1}")
        if not t.one_engine and any(v % t.grid for v in (b.row, b.col, b.rows, b.cols)):
            problems.append(f"{b}: not on the {t.grid} x {t.grid} grid")
    return problems


def _pair_problems(t: Target, a: Block, b: Block, c: int, turn: int) -> list:
    rows = _overlap(a.row, a.row_end, b.row, b.row_end)
    cols = _overlap(a.col, a.col_end, b.col, b.col_end)
    where = f"on core {c} in turn {turn}"
    if rows and cols:
        return [f"{a.name} and {b.name} overlap {where} (the same cells)"]
    out = []
    r_span = _span("row", max(a.row, b.row), min(a.row_end, b.row_end))
    c_span = _span("column", max(a.col, b.col), min(a.col_end, b.col_end))
    if t.one_engine:
        same_input = a.input is not None and a.input == b.input
        if rows and not (t.column_split and same_input):
            why = ("they read different inputs" if t.column_split else "this target has no column splitting")
            out.append(f"{a.name} and {b.name} share {r_span} {where}, but {why}: "
                       f"run them in different turns, or give each its own rows")
        if cols:
            out.append(f"{a.name} and {b.name} share {c_span} {where}: their totals would mix; "
                       f"move one to other columns or another turn")
        if not rows and not cols and not same_input and not t.block_diagonal:
            out.append(f"{a.name} and {b.name} read different inputs {where}, and this target has no "
                       f"block-diagonal packing")
    else:
        if rows and not t.rects_share_rows:
            out.append(f"{a.name} and {b.name} share {r_span} {where}: rectangles on this target may not "
                       f"share a row; move one diagonally or to another turn")
        if cols and not t.rects_share_cols:
            out.append(f"{a.name} and {b.name} share {c_span} {where}: rectangles on this target may not "
                       f"share a column; move one diagonally or to another turn")
    return out


def check(pl: Placement) -> Report:
    """Raise ``SFPlacementError`` listing every problem; return a ``Report`` when there is none."""
    t = pl.target
    problems = _limit_problems(pl)
    groups: dict = {}
    for b in pl.blocks:
        groups.setdefault((b.core, b.turn), []).append(b)
    for (c, turn), bs in sorted(groups.items()):
        if not t.one_engine and len(bs) > t.max_rects:
            problems.append(f"core {c}, turn {turn}: {len(bs)} rectangles, but {t.name} runs at most "
                            f"{t.max_rects} at once")
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                problems += _pair_problems(t, bs[i], bs[j], c, turn)
    if problems:
        head = f"placement breaks the rules ({len(problems)} problem{'s' if len(problems) > 1 else ''}):"
        raise SFPlacementError("\n  ".join([head] + problems[:20] + (["..."] if len(problems) > 20 else [])))
    busy = {k: sum(b.rows * b.cols for b in bs) / t.cells_per_core for k, bs in groups.items()}
    chip_busy = {}
    for (c, turn), bs in groups.items():
        chip_busy[turn] = chip_busy.get(turn, 0) + sum(b.rows * b.cols for b in bs) / t.cells
    overall = {}
    for c in sorted({k[0] for k in groups}):
        turns = sorted(tt for (cc, tt) in groups if cc == c)
        weights = []
        for tt in turns:
            cyc = [b.cycles for b in groups[(c, tt)]]
            weights.append(max(cyc) if all(cyc) else None)
        if all(w is not None for w in weights):
            overall[c] = sum(busy[(c, tt)] * w for tt, w in zip(turns, weights)) / sum(weights)
        else:
            overall[c] = sum(busy[(c, tt)] for tt in turns) / len(turns)
    return Report(t, busy, overall, chip_busy, list(pl.blocks))


def brute_force(pl: Placement) -> bool:
    """The same rules cell line by cell line (slow, for tests): True when the layout is fine."""
    t = pl.target
    names = [b.name for b in pl.blocks]
    if len(set(names)) != len(names):
        return False
    for b in pl.blocks:
        if b.rows < 1 or b.cols < 1 or b.row < 0 or b.col < 0 or b.row_end > t.rows or b.col_end > t.cols \
                or b.turn < 0 or not 0 <= b.core < t.cores:
            return False
        if not t.one_engine and any(v % t.grid for v in (b.row, b.col, b.rows, b.cols)):
            return False
    by_turn = {}
    for b in pl.blocks:
        by_turn.setdefault((b.core, b.turn), []).append(b)
    for bs in by_turn.values():
        if not t.one_engine and len(bs) > t.max_rects:
            return False
        row_users, col_users = {}, {}
        for b in bs:
            for r in range(b.row, b.row_end):
                row_users.setdefault(r, []).append(b)
            for c in range(b.col, b.col_end):
                col_users.setdefault(c, []).append(b)
        share_row, share_col = set(), set()
        for users, shared in ((row_users, share_row), (col_users, share_col)):
            for us in users.values():
                for i in range(len(us)):
                    for j in range(i + 1, len(us)):
                        shared.add((us[i].name, us[j].name))
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                a, b = bs[i], bs[j]
                k = (a.name, b.name)
                r, c = k in share_row or k[::-1] in share_row, k in share_col or k[::-1] in share_col
                if r and c:
                    return False
                if t.one_engine:
                    same = a.input is not None and a.input == b.input
                    if (r and not (t.column_split and same)) or c:
                        return False
                    if not r and not c and not same and not t.block_diagonal:
                        return False
                elif (r and not t.rects_share_rows) or (c and not t.rects_share_cols):
                    return False
    return True
