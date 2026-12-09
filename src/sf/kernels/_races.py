"""Race check for launch plans: prove, before a launch, that no two units touch the same words unsafely.

Why (Alosh, 9 Dec 2026, answers 12 to 14): two units writing the same address in one launch is
undefined behaviour.  The chip has no check for it and none is planned, so the driver must forbid
it and prove every plan race-free before launch.  There are no formal tools on the RTL; the proof
lives at the plan level, here.

A *unit* is whatever runs at the same time as the others with no way to wait for them: a block on
the v4.9.2 prototype (blocks land on any of the 4 tiles, and tiles cannot sync), an MXU on v4.10
and the production die (one thread = one MXU).  Inside one unit the program runs in order, so a
unit may write and then read its own words.

A plan lists every range of words each unit reads or writes in one launch.  The check is exact,
not a test: the ranges are finite intervals, so comparing every pair that overlaps covers every
word.  A plan passes only when
  1. no word is written by two different units                     (write / write race),
  2. no word one unit writes is read by another unit                (read / write race: the reader may
                                                                     see the old or the new value),
  3. every range lies inside the address space (16-bit: 0 .. 0xFFFF; nothing wraps), and
  4. no range touches a reserved window (v4.9.2: 0xFFC0 .. 0xFFFF holds the scratchpad, so host data
     there is never seen).
A unit's private scratchpad is not host memory; its addresses use Ra[5:0] (64 words), so an
address of 64 or more aliases a lower one.  ``scratch(...)`` ranges are checked for that and never
against other units.

    plan = LaunchPlan()
    plan.read("mxu0", 0x0100, 64, "x")
    plan.write("mxu0", 0x2000, 8, "y")
    plan.write("mxu1", 0x2004, 8, "y")      # overlaps mxu0's output
    check(plan)                              # raises SFRaceError naming both units and the words
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .._errors import SFDeviceError

ADDRESS_WORDS = 1 << 16          # LDR / STR reach all 64K words (answer 13)
SCRATCH_WORDS = 64               # Ra[5:0]
PROFILES = {                     # reserved host windows per target
    "v4.9.2": ((0xFFC0, 64, "the scratchpad window (host data there is never seen)"),),
    "v4.10": (),
}


class SFRaceError(SFDeviceError):
    """A launch plan where two units could touch the same words unsafely (caught before launch)."""


@dataclass(frozen=True)
class Access:
    unit: object
    kind: str            # "read", "write" or "scratch"
    start: int
    words: int
    label: str = ""

    @property
    def end(self) -> int:
        return self.start + self.words

    def __str__(self) -> str:
        what = f" ({self.label})" if self.label else ""
        return f"{self.unit} {self.kind}s 0x{self.start:04X}..0x{self.end - 1:04X}{what}"


@dataclass
class Proof:
    """What a passing check covered (returned by ``check``)."""
    units: int
    ranges: int
    words_written: int
    words_read: int
    pairs_compared: int

    def __str__(self) -> str:
        return (f"race-free: {self.units} units, {self.ranges} ranges, {self.words_written} words written, "
                f"{self.words_read} read, {self.pairs_compared} overlapping pairs compared")


@dataclass
class LaunchPlan:
    accesses: list = field(default_factory=list)

    def read(self, unit, start: int, words: int, label: str = "") -> "LaunchPlan":
        self._add(Access(unit, "read", int(start), int(words), label)); return self

    def write(self, unit, start: int, words: int, label: str = "") -> "LaunchPlan":
        self._add(Access(unit, "write", int(start), int(words), label)); return self

    def scratch(self, unit, start: int, words: int, label: str = "") -> "LaunchPlan":
        self._add(Access(unit, "scratch", int(start), int(words), label)); return self

    def _add(self, a: Access) -> None:
        if a.words < 0:
            raise ValueError(f"{a}: a negative size")
        if a.words:
            self.accesses.append(a)


def check(plan: LaunchPlan, target: str = "v4.10") -> Proof:
    """Raise ``SFRaceError`` listing every problem in ``plan``; return a ``Proof`` when there is none."""
    if target not in PROFILES:
        raise ValueError(f"unknown target {target!r}: one of {sorted(PROFILES)}")
    problems = []
    host = [a for a in plan.accesses if a.kind != "scratch"]
    for a in plan.accesses:
        if a.kind == "scratch":
            if a.start < 0 or a.end > SCRATCH_WORDS:
                problems.append(f"{a}: the scratchpad has {SCRATCH_WORDS} words (Ra[5:0]); "
                                f"addresses from {SCRATCH_WORDS} up alias lower ones")
            continue
        if a.start < 0 or a.end > ADDRESS_WORDS:
            problems.append(f"{a}: outside the 16-bit address space (0x0000..0xFFFF, nothing wraps)")
        for base, words, why in PROFILES[target]:
            if a.start < base + words and base < a.end:
                problems.append(f"{a}: touches 0x{base:04X}..0x{base + words - 1:04X}, {why}")
    # sweep: sort by start, keep the ranges still open; every overlapping pair is seen exactly once
    pairs = 0
    order = sorted(host, key=lambda a: (a.start, a.end))
    open_: list[Access] = []
    for a in order:
        open_ = [b for b in open_ if b.end > a.start]
        for b in open_:
            pairs += 1
            if a.unit == b.unit or (a.kind == "read" and b.kind == "read"):
                continue
            lo, hi = max(a.start, b.start), min(a.end, b.end)
            kind = "write / write" if a.kind == b.kind == "write" else "read / write"
            problems.append(f"{kind} race on 0x{lo:04X}..0x{hi - 1:04X}: {b} and {a}")
        open_.append(a)
    if problems:
        head = f"launch plan is not race-free ({len(problems)} problem{'s' if len(problems) > 1 else ''}):"
        raise SFRaceError("\n  ".join([head] + problems[:20] + (["..."] if len(problems) > 20 else [])))
    units = {a.unit for a in plan.accesses}
    return Proof(len(units), len(plan.accesses), sum(a.words for a in host if a.kind == "write"),
                 sum(a.words for a in host if a.kind == "read"), pairs)


def brute_force(plan: LaunchPlan, target: str = "v4.10") -> bool:
    """The same rules word by word (slow, for tests): True when the plan is race-free."""
    writer, readers = {}, {}
    for a in plan.accesses:
        if a.kind == "scratch":
            if a.start < 0 or a.end > SCRATCH_WORDS:
                return False
            continue
        if a.start < 0 or a.end > ADDRESS_WORDS:
            return False
        for base, words, _ in PROFILES[target]:
            if a.start < base + words and base < a.end:
                return False
        for w in range(a.start, a.end):
            if a.kind == "write":
                if writer.get(w, a.unit) != a.unit or readers.get(w, {a.unit}) - {a.unit}:
                    return False
                writer[w] = a.unit
            else:
                if writer.get(w, a.unit) != a.unit:
                    return False
                readers.setdefault(w, set()).add(a.unit)
    return True
