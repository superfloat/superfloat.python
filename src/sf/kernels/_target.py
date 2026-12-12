"""Target description: every hardware number the planner and the checks use (Alosh, 10 and 11 Dec 2026).

Nothing in the planner or the placement check is a constant.  When the hardware choice lands we change
the target, not the planner (Alosh, 11 Dec).

Today's v4.10 core is ONE engine: the whole array is one rectangle.  Two ways of putting several jobs
into it at once are free today:
* column splitting: jobs that read the same input sit side by side in columns (any width) and share
  the rows;
* block-diagonal packing: small jobs with different inputs each get their own rows and columns.
Being tested: cores where any i x j rectangle on a grid g (8, 16 or 32) runs as an independent engine,
with up to R (4 to 32) running at once, each refilling and draining on its own schedule.  ``being_tested(g, R)``
builds such a target from today's one.

Cycle model (until measured): a weight tile with M tokens costs ``M + clear - 1`` cycles, where clear
is the time for the last token's wave to leave the rectangle.  On the full 128 x 128 core clear is 152
(measured, run 10: the next SWAP comes 152 cycles after the last token starts; Alosh says plan with it
until the production stage fdp8p_lsp is measured).  Alosh, 11 Dec: most of it is activations crossing
the columns (about 34 cycles per 32 columns), a few cycles are partial sums going down the rows, and a
32 x 32 piece clears in about 35.  ``clear_fit`` is a straight line through those two points
(152 at 128 x 128, 35 at 32 x 32), weighted to the columns as he describes: an assumption, to replace
with measurements.  On a one-engine target the wave always crosses the whole array, so clear is always
``clear_full``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Target:
    name: str
    cores: int
    rows: int                       # rows of one core's array
    cols: int                       # columns of one core's array
    grid: int = 1                   # g: independent rectangles start and end on multiples of g
    max_rects: int = 1              # R: independent rectangles running at once on one core (1 = one engine)
    column_split: bool = True       # same-input jobs may share rows, side by side in columns
    block_diagonal: bool = True     # different-input jobs may share the engine on their own rows and columns
    rects_share_rows: bool = False  # line limits for independent rectangles (our reading of
    rects_share_cols: bool = False  #   "line limits"; to confirm with Alosh)
    acc_words: int | None = None    # 32-bit accumulator words per core (None: no limit known)
    clear_full: int = 152           # cycles for the last token's wave to leave the full array
    clear_fit: tuple = (34 / 32, 0.15625, -4.0)   # clear(r, c) ~ a*c + b*r + k for smaller rectangles
    launch_overhead: int | None = None  # cycles from START to the first instruction plus reading the
    #                                     status at DONE (not measured yet: None, left out of launch times)

    def __post_init__(self):
        for what in ("cores", "rows", "cols", "grid", "max_rects", "clear_full"):
            if int(getattr(self, what)) < 1:
                raise ValueError(f"Target {self.name!r}: {what} must be at least 1")
        if self.rows % self.grid or self.cols % self.grid:
            raise ValueError(f"Target {self.name!r}: the core ({self.rows} x {self.cols}) is not a whole "
                             f"number of {self.grid} x {self.grid} grid cells")
        if self.acc_words is not None and int(self.acc_words) < 1:
            raise ValueError(f"Target {self.name!r}: acc_words must be at least 1, or None")
        if self.launch_overhead is not None and int(self.launch_overhead) < 0:
            raise ValueError(f"Target {self.name!r}: launch_overhead must be 0 or more, or None")

    @property
    def one_engine(self) -> bool:
        return self.max_rects == 1

    @property
    def cells_per_core(self) -> int:
        return self.rows * self.cols

    @property
    def cells(self) -> int:
        return self.cores * self.cells_per_core

    def round_up(self, v: int) -> int:
        """``v`` rounded up to the grid (rectangles on an independent-rectangle target)."""
        return -(-int(v) // self.grid) * self.grid

    def clear_cycles(self, rows: int, cols: int) -> int:
        if self.one_engine or (rows >= self.rows and cols >= self.cols):
            return self.clear_full
        a, b, k = self.clear_fit
        return max(1, min(self.clear_full, math.ceil(a * cols + b * rows + k)))

    def tile_cycles(self, m: int, rows: int, cols: int) -> int:
        """Cycles for one weight tile on a rows x cols rectangle with ``m`` tokens (the model above)."""
        return int(m) + self.clear_cycles(rows, cols) - 1

    def max_tokens(self, cols: int) -> int | None:
        """Most tokens one tile can take before the accumulators are full (None: no limit known)."""
        return None if self.acc_words is None else max(1, self.acc_words // max(1, int(cols)))

    def __str__(self) -> str:
        how = ("one engine (column splits and block-diagonal packing)" if self.one_engine else
               f"up to {self.max_rects} independent rectangles on a {self.grid} x {self.grid} grid")
        return f"{self.name}: {self.cores:,} cores of {self.rows} x {self.cols}, {how}"


# Today's core on the 2 nm die: 128 cores of 128 x 128, one engine each.  Accumulators: 512 KB of
# 32-bit totals per core = 131,072 words, so a full-width tile takes up to 1,024 tokens (which is the
# 1,024 in Alosh's "87% at 1,024").
V410_2NM = Target("v4.10 core, 2 nm die", cores=128, rows=128, cols=128, acc_words=131_072)


def being_tested(g: int, r: int, base: Target = V410_2NM) -> Target:
    """The design being tested: independent g x g-grid rectangles, up to ``r`` at once per core."""
    return replace(base, name=f"{base.name}, tested g={g} R={r}", grid=int(g), max_rects=int(r))
