"""Placement check for work inside the cores of a chip: the "Sudoku rule", for any chip spec.

Why (Alosh, 10 Dec 2026): a developer may give a workload any i x j block of a core's array.  Two
workloads running at the same time cannot share a row or a column of one core (like Sudoku: they sit
diagonally or in separate rows and columns).  Workloads that would clash run one after the other
instead (asynchronous scheduling).  Which set and order of workloads is best is chosen by the
compiler ("automatic gear") or by the developer ("manual gear").  This module checks a chosen
placement; it does not choose one.

Chip spec (Alosh, later on 10 Dec): there will be chip classes (edge, about 10 W; desktop or
industrial, about 125 W; data centre, above 685 W) with different core counts and core sizes, so
nothing here may assume 128 cores, a 128 x 128 core or 32 x 32 blocks.  The developer is given a
``ChipSpec`` (how many cores, how big each one is) and every number below comes from it.  The
scheduling rule itself is the same on every chip; only the size of the board changes.

Our reading, to confirm with Alosh: inputs flow along a core's rows and running totals down its
columns, so two live blocks on one row would share input wires and two on one column would mix
their totals.  ``shared_line_ok=False`` (default) refuses any shared row or column, even a single
one; set it True if he says a one-line overlap is fine.

    spec = ChipSpec("my-chip", cores=4, rows=128, cols=128)
    pl = Placement(spec)
    pl.add("A", core=0, turn=0, row=0,  col=0,  rows=64, cols=64)
    pl.add("B", core=0, turn=0, row=64, col=64, rows=64, cols=64)   # diagonal to A: fine
    pl.add("C", core=0, turn=1, row=0,  col=0,  rows=128, cols=32)  # later turn: may reuse A's rows
    rep = check(pl)        # raises SFPlacementError on a clash; rep.busy[(0, 0)] == 0.5
    print(rep.map(0, 0))   # a small picture of core 0, turn 0
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .._errors import SFDeviceError


class SFPlacementError(SFDeviceError):
    """A placement that breaks the chip spec or the row / column rule."""


@dataclass(frozen=True)
class ChipSpec:
    """What the developer is told about a chip: how many cores, and how big each core's array is.

    ``preferred_block`` is optional and off by default: a block edge the chip runs best at, if a chip
    has one (the 2 nm design had 32).  Whether chips will publish such a number is a question for
    Alosh, so the check only names blocks that miss it and never refuses them.
    """
    name: str
    cores: int
    rows: int
    cols: int
    preferred_block: int | None = None

    def __post_init__(self):
        for what in ("cores", "rows", "cols"):
            if int(getattr(self, what)) < 1:
                raise ValueError(f"ChipSpec {self.name!r}: {what} must be at least 1")
        if self.preferred_block is not None and int(self.preferred_block) < 1:
            raise ValueError(f"ChipSpec {self.name!r}: preferred_block must be at least 1, or None")

    @property
    def cells_per_core(self) -> int:
        return self.rows * self.cols

    @property
    def cells(self) -> int:
        return self.cores * self.cells_per_core

    def __str__(self) -> str:
        s = (f"{self.name}: {self.cores:,} cores, each {self.rows} x {self.cols} "
             f"({self.cells:,} cells in all)")
        if self.preferred_block:
            s += f", runs best on {self.preferred_block}-aligned blocks"
        return s


# The one chip whose numbers we have today: the 2 nm production design (128 MXUs of 128 x 128).
# An example, not a default: every check takes the spec it is given.
ATREIDES_2NM = ChipSpec("atreides-2nm", cores=128, rows=128, cols=128)


@dataclass(frozen=True)
class Block:
    name: str
    core: int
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

    def __str__(self) -> str:
        return (f"{self.name} (core {self.core}, turn {self.turn}: rows {self.row}..{self.row_end - 1}, "
                f"cols {self.col}..{self.col_end - 1})")


@dataclass
class Placement:
    """Blocks of work placed on the cores of one chip, described by ``spec``."""
    spec: ChipSpec
    blocks: list = field(default_factory=list)

    def add(self, name, *, core: int, turn: int, row: int, col: int, rows: int, cols: int,
            cycles: int = 0) -> "Placement":
        self.blocks.append(Block(str(name), int(core), int(turn), int(row), int(col), int(rows), int(cols),
                                 int(cycles)))
        return self


@dataclass
class Report:
    """What a passing check found."""
    spec: ChipSpec
    busy: dict          # (core, turn) -> share of that core's array its blocks cover
    overall: dict       # core -> busy over all its turns (weighted by cycles when every block gives them)
    chip_busy: dict     # turn -> share of the whole chip's cells in use in that turn
    off_preferred: list  # blocks not on preferred_block boundaries (empty when the spec names none)
    blocks: list

    def map(self, core: int, turn: int, cell: int | None = None) -> str:
        """A text picture of one core in one turn: one character per cell x cell square.

        By default ``cell`` is chosen so the picture is at most 16 characters across.
        """
        cell = cell or max(1, -(-max(self.spec.rows, self.spec.cols) // 16))
        nr, nc = -(-self.spec.rows // cell), -(-self.spec.cols // cell)
        grid = [["." for _ in range(nc)] for _ in range(nr)]
        for b in self.blocks:
            if b.core == core and b.turn == turn:
                ch = b.name[0]
                for r in range(b.row // cell, -(-b.row_end // cell)):
                    for c in range(b.col // cell, -(-b.col_end // cell)):
                        grid[r][c] = ch
        return "\n".join(" ".join(row) for row in grid)

    def __str__(self) -> str:
        lines = [f"placement ok on {self.spec.name}: {len(self.blocks)} blocks"]
        for (c, t), f in sorted(self.busy.items()):
            lines.append(f"  core {c}, turn {t}: {100 * f:.1f}% of the core in use")
        for c, f in sorted(self.overall.items()):
            lines.append(f"  core {c}, all turns: {100 * f:.1f}%")
        for t, f in sorted(self.chip_busy.items()):
            lines.append(f"  whole chip, turn {t}: {100 * f:.2f}% of all cells in use")
        if self.off_preferred:
            lines.append(f"  not {self.spec.preferred_block}-aligned (allowed, but this chip runs best "
                         f"aligned): " + ", ".join(self.off_preferred))
        return "\n".join(lines)


def _overlap(a0, a1, b0, b1):
    return max(a0, b0) < min(a1, b1)


def _spec_problems(pl: Placement) -> list:
    s, problems = pl.spec, []
    names = [b.name for b in pl.blocks]
    for n in sorted({n for n in names if names.count(n) > 1}):
        problems.append(f"the name {n!r} is used twice")
    for b in pl.blocks:
        if b.rows < 1 or b.cols < 1:
            problems.append(f"{b}: a block needs at least 1 row and 1 column")
        if b.row < 0 or b.col < 0 or b.row_end > s.rows or b.col_end > s.cols:
            problems.append(f"{b}: outside the core's {s.rows} x {s.cols} array on {s.name}")
        if b.turn < 0:
            problems.append(f"{b}: turn numbers start at 0")
        if not 0 <= b.core < s.cores:
            problems.append(f"{b}: {s.name} has cores 0..{s.cores - 1}")
    return problems


def check(pl: Placement, *, shared_line_ok: bool = False) -> Report:
    """Raise ``SFPlacementError`` listing every problem; return a ``Report`` when there is none."""
    s = pl.spec
    problems = _spec_problems(pl)
    groups: dict = {}
    for b in pl.blocks:
        groups.setdefault((b.core, b.turn), []).append(b)
    for (c, t), bs in sorted(groups.items()):
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                a, b = bs[i], bs[j]
                rows = _overlap(a.row, a.row_end, b.row, b.row_end)
                cols = _overlap(a.col, a.col_end, b.col, b.col_end)
                if rows and cols:
                    problems.append(f"{a.name} and {b.name} overlap on core {c} in turn {t} (the same cells)")
                    continue
                for shared, lo, hi, what in ((rows, max(a.row, b.row), min(a.row_end, b.row_end), "row"),
                                             (cols, max(a.col, b.col), min(a.col_end, b.col_end), "column")):
                    if shared and not (shared_line_ok and hi - lo == 1):
                        span = f"{what} {lo}" if hi - lo == 1 else f"{what}s {lo}..{hi - 1}"
                        problems.append(f"{a.name} and {b.name} share {span} on core {c} in turn {t}: "
                                        f"run them in different turns, or move one diagonally")
    if problems:
        head = f"placement breaks the rules ({len(problems)} problem{'s' if len(problems) > 1 else ''}):"
        raise SFPlacementError("\n  ".join([head] + problems[:20] + (["..."] if len(problems) > 20 else [])))
    busy = {k: sum(b.rows * b.cols for b in bs) / s.cells_per_core for k, bs in groups.items()}
    chip_busy = {}
    for (c, t), bs in groups.items():
        chip_busy[t] = chip_busy.get(t, 0) + sum(b.rows * b.cols for b in bs) / s.cells
    overall = {}
    for c in sorted({k[0] for k in groups}):
        turns = sorted(t for (cc, t) in groups if cc == c)
        weights = []
        for t in turns:
            cyc = [b.cycles for b in groups[(c, t)]]
            weights.append(max(cyc) if all(cyc) else None)
        if all(w is not None for w in weights):
            overall[c] = sum(busy[(c, t)] * w for t, w in zip(turns, weights)) / sum(weights)
        else:
            overall[c] = sum(busy[(c, t)] for t in turns) / len(turns)
    p = s.preferred_block
    off = [b.name for b in pl.blocks if p and any(v % p for v in (b.row, b.col, b.rows, b.cols))]
    return Report(s, busy, overall, chip_busy, off, list(pl.blocks))


def brute_force(pl: Placement, *, shared_line_ok: bool = False) -> bool:
    """The same rule row by row and column by column (slow, for tests): True when the placement is fine."""
    s = pl.spec
    names = [b.name for b in pl.blocks]
    if len(set(names)) != len(names):
        return False
    for b in pl.blocks:
        if b.rows < 1 or b.cols < 1 or b.row < 0 or b.col < 0 or b.row_end > s.rows or b.col_end > s.cols \
                or b.turn < 0 or not 0 <= b.core < s.cores:
            return False
    seen_row, seen_col = {}, {}
    for b in pl.blocks:
        for r in range(b.row, b.row_end):
            seen_row.setdefault((b.core, b.turn, r), []).append(b)
        for c in range(b.col, b.col_end):
            seen_col.setdefault((b.core, b.turn, c), []).append(b)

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
