"""Target description: every hardware number the planner and the checks use.

Nothing in the planner or the placement check is a constant: a different chip is a different target.

Today's v4.10 core is ONE engine: the whole array is one rectangle.  Two ways of putting several jobs
into it at once:
* column splitting: jobs that read the same input sit side by side in columns (any width) and share
  the rows;
* block-diagonal packing: small jobs with different inputs each get their own rows and columns.

Cycle model (until measured): a weight tile with M tokens costs ``M + clear - 1`` cycles, where clear
is the time for the last token's wave to leave the array (``clear_full``; 152 measured on the full
128 x 128 core: the next SWAP comes 152 cycles after the last token starts).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Target:
    name: str
    cores: int
    rows: int                       # rows of one core's array
    cols: int                       # columns of one core's array
    column_split: bool = True       # same-input jobs may share rows, side by side in columns
    block_diagonal: bool = True     # different-input jobs may share the engine on their own rows and columns
    acc_words: int | None = None    # 32-bit accumulator words per core (None: no limit known)
    clear_full: int = 152           # cycles for the last token's wave to leave the full array
    launch_overhead: int | None = None  # cycles from START to the first instruction plus reading the
    #                                     status at DONE (not measured yet: None, left out of launch times)

    def __post_init__(self):
        for what in ("cores", "rows", "cols", "clear_full"):
            if int(getattr(self, what)) < 1:
                raise ValueError(f"Target {self.name!r}: {what} must be at least 1")
        if self.acc_words is not None and int(self.acc_words) < 1:
            raise ValueError(f"Target {self.name!r}: acc_words must be at least 1, or None")
        if self.launch_overhead is not None and int(self.launch_overhead) < 0:
            raise ValueError(f"Target {self.name!r}: launch_overhead must be 0 or more, or None")

    @property
    def cells_per_core(self) -> int:
        return self.rows * self.cols

    @property
    def cells(self) -> int:
        return self.cores * self.cells_per_core

    def clear_cycles(self, rows: int, cols: int) -> int:
        """The wave always crosses the whole array on a one-engine core."""
        return self.clear_full

    def tile_cycles(self, m: int, rows: int, cols: int) -> int:
        """Cycles for one weight tile with ``m`` tokens (the model above)."""
        return int(m) + self.clear_cycles(rows, cols) - 1

    def max_tokens(self, cols: int) -> int | None:
        """Most tokens one tile can take before the accumulators are full (None: no limit known)."""
        return None if self.acc_words is None else max(1, self.acc_words // max(1, int(cols)))

    def __str__(self) -> str:
        return (f"{self.name}: {self.cores:,} cores of {self.rows} x {self.cols}, "
                f"one engine (column splits and block-diagonal packing)")


# Today's core on the 2 nm die: 128 cores of 128 x 128, one engine each.  Accumulators: 131,072 32-bit
# words per core, so a full-width tile takes up to 1,024 tokens.
V410_2NM = Target("v4.10 core, 2 nm die", cores=128, rows=128, cols=128, acc_words=131_072)
