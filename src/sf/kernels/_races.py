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
  3. every range lies inside the address space (``address_bits`` wide; nothing wraps),
  4. every range lies inside ONE region of the memory map (it may not run from one region into the
     next), and no range touches a reserved region (v4.9.2: 0xFFC0 .. 0xFFFF holds the scratchpad, so
     host data there is never seen).
A region marked ``per_unit`` (a per-core scratchpad or accumulators in a production map) is private:
every unit has its own copy at the same addresses, so ranges there never race with other units.
The v4.x instruction scratchpad is addressed with Ra[5:0] (64 words), so an address of 64 or more
aliases a lower one; ``scratch(...)`` ranges are checked for that and never against other units.

Memory map (Alosh, 11 Dec 2026, answer 5): the production address map is still being settled (base
registers per core from the launch table, DMA into a local window, or wider address registers), so
the address width and the region list are settings (``MemoryMap``), not constants.  ``MAPS`` keeps
the 16-bit models of v4.9.2 and v4.10 for testing against superfloat.sim; ``target=`` takes one of
their names or any ``MemoryMap``.

    plan = LaunchPlan()
    plan.read("mxu0", 0x0100, 64, "x")
    plan.write("mxu0", 0x2000, 8, "y")
    plan.write("mxu1", 0x2004, 8, "y")      # overlaps mxu0's output
    check(plan)                              # raises SFRaceError naming both units and the words
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .._errors import SFDeviceError

ADDRESS_WORDS = 1 << 16          # v4.x: LDR / STR reach all 64K words (answer 13 of 9 Dec)
SCRATCH_WORDS = 64               # v4.x: Ra[5:0]


@dataclass(frozen=True)
class Region:
    """One named stretch of the address space."""
    name: str
    start: int
    words: int
    per_unit: bool = False     # every unit has its own copy here (no races between units)
    reserved: bool = False     # host data may not be placed here
    why: str = ""

    @property
    def end(self) -> int:
        return self.start + self.words


@dataclass(frozen=True)
class MemoryMap:
    """What the race check is told about the address space.  No regions: the whole space is one
    shared region."""
    name: str
    address_bits: int = 16
    regions: tuple = ()
    scratch_words: int = SCRATCH_WORDS

    def __post_init__(self):
        if int(self.address_bits) < 1 or int(self.scratch_words) < 1:
            raise ValueError(f"MemoryMap {self.name!r}: address_bits and scratch_words must be at least 1")
        size = 1 << int(self.address_bits)
        rs = sorted(self.regions, key=lambda g: g.start)
        for g in rs:
            if g.words < 1 or g.start < 0 or g.end > size:
                raise ValueError(f"MemoryMap {self.name!r}: region {g.name!r} is empty or outside the "
                                 f"{self.address_bits}-bit space")
        for a, b in zip(rs, rs[1:]):
            if b.start < a.end:
                raise ValueError(f"MemoryMap {self.name!r}: regions {a.name!r} and {b.name!r} overlap")

    @property
    def size(self) -> int:
        return 1 << int(self.address_bits)

    def region_of(self, start: int, end: int):
        """The region holding all of [start, end), or None."""
        if not self.regions:
            return Region("memory", 0, self.size)
        for g in self.regions:
            if g.start <= start and end <= g.end:
                return g
        return None


MAPS = {                         # 16-bit models, for testing against superfloat.sim
    "v4.9.2": MemoryMap("v4.9.2", 16, (
        Region("host memory", 0x0000, 0xFFC0),
        Region("scratchpad window", 0xFFC0, 64, reserved=True,
               why="the scratchpad window (host data there is never seen)"))),
    "v4.10": MemoryMap("v4.10", 16),
}
PROFILES = MAPS                  # older name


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


def _map(target) -> MemoryMap:
    if isinstance(target, MemoryMap):
        return target
    if target not in MAPS:
        raise ValueError(f"unknown target {target!r}: one of {sorted(MAPS)}, or a MemoryMap")
    return MAPS[target]


def _range_problems(a: Access, mm: MemoryMap):
    """Problems with one range on its own, and whether it is shared (raced against other units)."""
    if a.kind == "scratch":
        if a.start < 0 or a.end > mm.scratch_words:
            return [f"{a}: the scratchpad has {mm.scratch_words} words (Ra[5:0]); "
                    f"addresses from {mm.scratch_words} up alias lower ones"], False
        return [], False
    if a.start < 0 or a.end > mm.size:
        return [f"{a}: outside the {mm.address_bits}-bit address space "
                f"(0x0000..0x{mm.size - 1:04X}, nothing wraps)"], False
    out = [f"{a}: touches 0x{g.start:04X}..0x{g.end - 1:04X}, {g.why or g.name + ' (reserved)'}"
           for g in mm.regions if g.reserved and a.start < g.end and g.start < a.end]
    if out:
        return out, False
    g = mm.region_of(a.start, a.end)
    if g is None:
        names = [g.name for g in mm.regions if a.start < g.end and g.start < a.end]
        where = " and ".join(names) if names else "no region"
        return [f"{a}: not inside one region of the {mm.name} map (it touches {where})"], False
    return [], not g.per_unit


def check(plan: LaunchPlan, target="v4.10") -> Proof:
    """Raise ``SFRaceError`` listing every problem in ``plan``; return a ``Proof`` when there is none.

    ``target`` is a name in ``MAPS`` ("v4.10", "v4.9.2") or a ``MemoryMap``."""
    mm = _map(target)
    problems = []
    host = []
    for a in plan.accesses:
        out, shared = _range_problems(a, mm)
        problems += out
        if shared:
            host.append(a)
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


def brute_force(plan: LaunchPlan, target="v4.10") -> bool:
    """The same rules word by word (slow, for tests): True when the plan is race-free."""
    mm = _map(target)
    writer, readers = {}, {}
    for a in plan.accesses:
        if a.kind == "scratch":
            if a.start < 0 or a.end > mm.scratch_words:
                return False
            continue
        if a.start < 0 or a.end > mm.size:
            return False
        home = set()
        for w in range(a.start, a.end):
            hit = [g for g in mm.regions if g.start <= w < g.end] if mm.regions else [Region("memory", 0, mm.size)]
            if not hit or hit[0].reserved:
                return False
            home.add(hit[0])
        if len(home) != 1:
            return False
        if next(iter(home)).per_unit:
            continue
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
