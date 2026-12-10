"""Placement check for work inside an MXU: the "Sudoku rule" for sub-blocks of the 128 x 128 array.

Why (Alosh, 10 Dec 2026): a developer may give a workload any i x j block of an MXU's 128 x 128
array, not only whole 32 x 32 macros.  32 x 32-aligned blocks are the fastest and use the least
power; any size is allowed for freedom.  Two workloads running at the same time cannot share a row
or a column of the array (like Sudoku: they sit diagonally or in separate rows and columns).
Workloads that would clash run one after the other instead (asynchronous scheduling).  Which set
and order of workloads is best is chosen by the compiler ("automatic gear") or by the developer
("manual gear").  This module checks a chosen placement; it does not choose one.

Our reading, to confirm with Alosh: inputs flow along the array's rows and running totals down its
columns, so two live blocks on one row would share input wires and two on one column would mix
their totals.  ``shared_line_ok=False`` (default) refuses any shared row or column, even a single
one; set it True if he says a one-line overlap is fine.

    pl = Placement()
    pl.add("A", mxu=0, turn=0, row=0,  col=0,  rows=64, cols=64)
    pl.add("B", mxu=0, turn=0, row=64, col=64, rows=64, cols=64)   # diagonal to A: fine
    pl.add("C", mxu=0, turn=1, row=0,  col=0,  rows=128, cols=32)  # later turn: may reuse A's rows
    rep = check(pl)        # raises SFPlacementError on a clash; rep.busy[(0, 0)] == 0.5
    print(rep.map(0, 0))   # a 16 x 16 picture of MXU 0, turn 0
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .._errors import SFDeviceError

SIZE = 128          # the MXU array: 128 x 128 (4 x 4 macros of 32 x 32)
MACRO = 32          # a hardware macro: aligned blocks are the fastest and lowest power (Alosh)


class SFPlacementError(SFDeviceError):
    """A placement where two workloads running at the same time share a row or a column of one MXU."""


@dataclass(frozen=True)
class Block:
    name: str
    mxu: int
    turn: int
    row: int
    col: int
    rows: int
    cols: int
    cycles: int = 0     # optional: how long it runs, to weight the busy figure across turns

    @property
    def row_end(self) -> int:
        return self.row + self.rows

    @property
    def col_end(self) -> int:
        return self.col + self.cols

    @property
    def aligned(self) -> bool:
        return all(v % MACRO == 0 for v in (self.row, self.col, self.rows, self.cols))

    def __str__(self) -> str:
        return (f"{self.name} (MXU {self.mxu}, turn {self.turn}: rows {self.row}..{self.row_end - 1}, "
                f"cols {self.col}..{self.col_end - 1})")


@dataclass
class Placement:
    blocks: list = field(default_factory=list)

    def add(self, name, *, mxu: int, turn: int, row: int, col: int, rows: int, cols: int,
            cycles: int = 0) -> "Placement":
        self.blocks.append(Block(str(name), int(mxu), int(turn), int(row), int(col), int(rows), int(cols),
                                 int(cycles)))
        return self


@dataclass
class Report:
    """What a passing check found."""
    busy: dict          # (mxu, turn) -> fraction of the 128 x 128 array its blocks cover
    overall: dict       # mxu -> busy over all its turns (weighted by cycles when every block gives them)
    unaligned: list     # names of blocks not on 32 x 32 macro boundaries (allowed; slower, more power)
    blocks: list

    def map(self, mxu: int, turn: int, cell: int = 8) -> str:
        """A text picture of one MXU in one turn: one character per cell x cell square (8: 16 x 16)."""
        n = SIZE // cell
        grid = [["." for _ in range(n)] for _ in range(n)]
        for b in self.blocks:
            if b.mxu == mxu and b.turn == turn:
                ch = b.name[0]
                for r in range(b.row // cell, -(-b.row_end // cell)):
                    for c in range(b.col // cell, -(-b.col_end // cell)):
                        grid[r][c] = ch
        return "\n".join(" ".join(row) for row in grid)

    def __str__(self) -> str:
        lines = [f"placement ok: {len(self.blocks)} blocks"]
        for (m, t), f in sorted(self.busy.items()):
            lines.append(f"  MXU {m}, turn {t}: {100 * f:.1f}% of the array in use")
        for m, f in sorted(self.overall.items()):
            lines.append(f"  MXU {m}, all turns: {100 * f:.1f}%")
        if self.unaligned:
            lines.append("  not 32-aligned (allowed, but slower and more power): " + ", ".join(self.unaligned))
        return "\n".join(lines)


def _overlap(a0, a1, b0, b1):
    return max(a0, b0) < min(a1, b1)


def check(pl: Placement, *, shared_line_ok: bool = False) -> Report:
    """Raise ``SFPlacementError`` listing every problem; return a ``Report`` when there is none."""
    problems = []
    names = [b.name for b in pl.blocks]
    for n in sorted({n for n in names if names.count(n) > 1}):
        problems.append(f"the name {n!r} is used twice")
    for b in pl.blocks:
        if b.rows < 1 or b.cols < 1:
            problems.append(f"{b}: a block needs at least 1 row and 1 column")
        if b.row < 0 or b.col < 0 or b.row_end > SIZE or b.col_end > SIZE:
            problems.append(f"{b}: outside the {SIZE} x {SIZE} array")
        if b.mxu < 0 or b.turn < 0:
            problems.append(f"{b}: MXU and turn numbers start at 0")
    groups: dict = {}
    for b in pl.blocks:
        groups.setdefault((b.mxu, b.turn), []).append(b)
    for (m, t), bs in sorted(groups.items()):
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                a, b = bs[i], bs[j]
                rows = _overlap(a.row, a.row_end, b.row, b.row_end)
                cols = _overlap(a.col, a.col_end, b.col, b.col_end)
                if rows and cols:
                    problems.append(f"{a.name} and {b.name} overlap on MXU {m} in turn {t} (the same cells)")
                    continue
                for shared, lo, hi, what in ((rows, max(a.row, b.row), min(a.row_end, b.row_end), "row"),
                                             (cols, max(a.col, b.col), min(a.col_end, b.col_end), "column")):
                    if shared and not (shared_line_ok and hi - lo == 1):
                        span = f"{what} {lo}" if hi - lo == 1 else f"{what}s {lo}..{hi - 1}"
                        problems.append(f"{a.name} and {b.name} share {span} on MXU {m} in turn {t}: "
                                        f"run them in different turns, or move one diagonally")
    if problems:
        head = f"placement breaks the row / column rule ({len(problems)} problem{'s' if len(problems) > 1 else ''}):"
        raise SFPlacementError("\n  ".join([head] + problems[:20] + (["..."] if len(problems) > 20 else [])))
    busy = {k: sum(b.rows * b.cols for b in bs) / (SIZE * SIZE) for k, bs in groups.items()}
    overall = {}
    for m in sorted({k[0] for k in groups}):
        turns = sorted(t for (mm, t) in groups if mm == m)
        weights = []
        for t in turns:
            cyc = [b.cycles for b in groups[(m, t)]]
            weights.append(max(cyc) if all(cyc) else None)
        if all(w is not None for w in weights):
            tot = sum(weights)
            overall[m] = sum(busy[(m, t)] * w for t, w in zip(turns, weights)) / tot
        else:
            overall[m] = sum(busy[(m, t)] for t in turns) / len(turns)
    return Report(busy, overall, [b.name for b in pl.blocks if not b.aligned], list(pl.blocks))


def brute_force(pl: Placement, *, shared_line_ok: bool = False) -> bool:
    """The same rule row by row and column by column (slow, for tests): True when the placement is fine."""
    seen_row, seen_col = {}, {}
    names = [b.name for b in pl.blocks]
    if len(set(names)) != len(names):
        return False
    for b in pl.blocks:
        if b.rows < 1 or b.cols < 1 or b.row < 0 or b.col < 0 or b.row_end > SIZE or b.col_end > SIZE \
                or b.mxu < 0 or b.turn < 0:
            return False
    for b in pl.blocks:
        for r in range(b.row, b.row_end):
            seen_row.setdefault((b.mxu, b.turn, r), []).append(b)
        for c in range(b.col, b.col_end):
            seen_col.setdefault((b.mxu, b.turn, c), []).append(b)
    def count_pairs(seen):
        shared = {}
        for bs in seen.values():
            for i in range(len(bs)):
                for j in range(i + 1, len(bs)):
                    k = (bs[i].name, bs[j].name)
                    shared[k] = shared.get(k, 0) + 1
        return shared
    rows, cols = count_pairs(seen_row), count_pairs(seen_col)
    for k in set(rows) | set(cols):
        r, c = rows.get(k, 0), cols.get(k, 0)
        if r and c:
            return False                         # the same cells
        if (r and not (shared_line_ok and r == 1)) or (c and not (shared_line_ok and c == 1)):
            return False
    return True
