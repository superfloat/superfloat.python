"""Wide matmul on the chip as a library call: Alosh's hand-written gemm / gemv programs, no compiler.

    from sf.kernels._chipmm import ChipMatmul
    mm = ChipMatmul()                            # superfloat.sim, programs from a superfloat.gpu checkout
    codes = mm(a, w, shift, bits=16)             # (M, K) @ (K, N) codes, one POP shift per output
    mm.report                                    # launches, cycles, bus reads and writes

This is the "matmuls as library calls first, full SF IR later" path (the
compiler meeting): a linear layer runs as a call to a hand-tuned chip program
(superfloat.gpu ``test/gpt2/kernels_v4.py``) instead of a compiled kernel.
The host side is ours: it splits the matmul into blocks of 8 output columns
(gemv: one token; gemm: 8 tokens), writes each launch's data window in the
program's layout, runs the launches and reads the outputs back.  The answer
must equal ``sf._linalg.matmul_wide_codes`` (the MX model) bit for bit.

The window of one launch (compiler_v4.9.2.md 4.3, kernels_v4.py):
  words 0 .. 127   the block table: block b's x, weight, output and POP operand bases at 4b .. 4b + 3
  then             per output-column tile, its weights in WL order (chunk by chunk, rows K = 7 .. 0)
                   per token tile, its activations (gemv: x[k]; gemm: chunk by chunk, token by token)
                   per block, its 8 (gemv) or 64 (gemm) POP operands, slot << 8 | (shift & 63)
                   per block, its 8 or 64 outputs
Codes are sign-magnitude, left-aligned in 16 bits (the SF8 unit takes the top
byte).  At most 31 blocks a launch; a launch's x region never crosses 0x8000
(the program's loop compare is signed).

Packed weights (``packed="auto"``, the default): even widths below sf16 send
each 8 weights of a column as n-bit codes in n/2 words, through the programs'
packed (WLQ) path.  Same bits, fewer bus words: measured on superfloat.sim at
K = 768, decode (gemv) 1.64x fewer cycles at sf8 and 1.21x at sf12, prefill
(gemm) 1.29x at sf8.  sf16 stays unpacked (packing it is slower).

The 64K-word window: one gemm block needs 8 x K activation words and 8 x K
weight words, so above K of about 4,080 it does not fit.  Then the call runs
as gemv, one token a block, with the same bits (an output depends only on its
row, column and shift), up to K of about 7,260; tokens share a column tile's
weights within a launch.  ``report.fallback`` says it happened.  Beyond that
the program has to change (Alosh).  A window that holds one block uses one of
the chip's four tiles, so deep layers also cost more cycles per MAC
(GPT-2's K = 3072 layer: 4.06 against about 2.3).

The programs are Superfloat's IP: they are imported from a superfloat.gpu
checkout (``SUPERFLOAT_GPU``, or ``gpu=`` here), never copied into sf.
"""
from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass, field

import numpy as np

from .._errors import SFDeviceError, SFUnsupportedError
from . import _races

N = 8                       # columns per block (one per thread), K values per chunk, tokens per gemm block
MAX_BLOCKS = 31
TABLE_WORDS = 4 * MAX_BLOCKS + 4
TOP = 0xFFC0                # 0xFFC0 .. 0xFFFF is the scratchpad: the host's data there is never seen


def _kernels(gpu: str | None):
    """kernels_v4 from a superfloat.gpu checkout (it puts its own helpers on sys.path)."""
    gpu = gpu or os.environ.get("SUPERFLOAT_GPU")
    if not gpu:
        raise SFUnsupportedError("the chip's matmul programs come from a superfloat.gpu checkout: "
                                 "set SUPERFLOAT_GPU or pass gpu=")
    path = os.path.join(gpu, "test", "gpt2")
    if not os.path.isfile(os.path.join(path, "kernels_v4.py")):
        raise SFUnsupportedError(f"{path} has no kernels_v4.py (a superfloat.gpu checkout at v4.9.2?)")
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module("kernels_v4")


def to_word(code: int, bits: int) -> int:
    """A signed sfN code as the MX engine's operand word: sign-magnitude, left-aligned in 16 bits."""
    return (0x8000 if code < 0 else 0) | (abs(int(code)) << (16 - bits))


def from_word(word: int, bits: int) -> int:
    mag = (word & 0x7FFF) >> (16 - bits)
    return -mag if word & 0x8000 else mag


def unit_for(bits: int) -> int:
    """The MX block that takes sfN: SF8 for sf4 to sf8, SF16 for sf9 to sf16 (spec 1.5.0)."""
    if not 4 <= bits <= 16:
        raise SFUnsupportedError(f"sf{bits}: the MX engine takes sf4 to sf16")
    return 8 if bits <= 8 else 16


@dataclass
class Report:
    kernel: str = ""
    launches: list = field(default_factory=list)   # superfloat.sim's report per launch
    packed: bool = False                           # weights went in packed (n/2 words per 8 values)
    simulated: int = 0                             # launches that really ran on superfloat.sim (fast mode: fewer)
    fallback: bool = False                         # several tokens ran as gemv: an 8-token gemm block did not fit

    @property
    def cycles(self) -> int:
        return sum(r["cycles"] for r in self.launches)

    @property
    def data_reads(self) -> int:
        return sum(r["data_reads"] for r in self.launches)


def weight_words(W: np.ndarray, bits: int = 16, packed: bool = False) -> np.ndarray:
    """A (K, 8) tile of operand words in the order the program loads them.

    Unpacked: chunk by chunk, rows K = 7 .. 0, each row's 8 columns (WL order).  Packed (even widths, the
    programs' WLQ path): per chunk, column c's 8 weights (rows 7 .. 0) as n-bit sign-magnitude codes, MSB
    first, in n/2 words; the chunk's words go word 0 of every column, then word 1, ...  Both layouts equal
    kernels_v4.weight_words (tests/test_chipmm.py)."""
    W = np.asarray(W, dtype=np.int64)
    rows = W.reshape(-1, N, N)[:, ::-1, :]                    # (chunks, rows 7..0, columns)
    if not packed:
        return rows.reshape(-1)
    if bits % 2 or not 4 <= bits <= 16:
        raise SFUnsupportedError(f"packed weights need an even width from 4 to 16, not sf{bits}")
    codes = (rows >> (16 - bits)) & ((1 << bits) - 1)          # left-aligned word -> n-bit sign-magnitude
    lanes = codes.transpose(0, 2, 1)                           # (chunks, column, 8 values)
    bitarr = (lanes[..., None] >> np.arange(bits - 1, -1, -1)) & 1
    bitarr = bitarr.reshape(lanes.shape[0], N, bits // 2, 16)  # 8 values x n bits = n/2 words
    words = (bitarr << np.arange(15, -1, -1)).sum(-1)          # (chunks, column, word)
    return words.transpose(0, 2, 1).reshape(-1)


def act_words(A: np.ndarray) -> np.ndarray:
    """An (8, K) token tile in gemm order: chunk by chunk, tokens 0 .. 7, lanes 0 .. 7 (kernels_v4.act_words)."""
    return A.reshape(N, -1, N).transpose(1, 0, 2).reshape(-1)


def encode(codes: np.ndarray, bits: int) -> np.ndarray:
    """``to_word`` for an array."""
    c = np.asarray(codes, dtype=np.int64)
    return np.where(c < 0, 0x8000, 0) | (np.abs(c) << (16 - bits))


def decode(words: np.ndarray, bits: int) -> np.ndarray:
    w = np.asarray(words, dtype=np.int64)
    mag = (w & 0x7FFF) >> (16 - bits)
    return np.where(w & 0x8000, -mag, mag)


class _Window:
    """One launch's data window, as a dense word array (written to the chip in one go)."""

    def __init__(self):
        self.words = np.zeros(TOP, dtype=np.int64)
        self.top = TABLE_WORDS
        self.blocks = 0

    @staticmethod
    def _base(top: int, words: int, no_cross: bool) -> int:
        """Where a region of ``words`` goes when the window is filled up to ``top``."""
        return 0x8000 if no_cross and top < 0x8000 < top + words else top   # x loops compare signed

    def fits(self, regions) -> bool:
        """Whether every (words, no_cross) region still fits, placed in order."""
        top = self.top
        for words, no_cross in regions:
            top = self._base(top, words, no_cross) + words
        return top <= TOP

    def alloc(self, words: int, no_cross: bool = False) -> int:
        base = self._base(self.top, words, no_cross)
        self.top = base + words
        assert self.top <= TOP, "window overflow"
        return base

    def put(self, base: int, words) -> None:
        words = np.asarray(words)
        self.words[base:base + words.size] = words


class ChipMatmul:
    """``(a @ w)`` with one POP shift per output, on superfloat.sim, through the chip's own programs.

    ``a`` (M, K), ``w`` (K, N) and ``shift`` (broadcastable to (M, N)) are
    signed sfN codes and ints in -32..31.  M = 1 runs the gemv program (one
    token a block), any other M the gemm program (8 tokens a block); M, K and N
    are padded with zeros to whole tiles of 8.
    """

    def __init__(self, gpu: str | None = None, sim=None, version: str = "v4.9.2", packed="auto",
                 mode: str = "sim", check_rate: float = 0.01, seed: int = 0, race_check: bool = True) -> None:
        """``mode="sim"``: every launch runs on superfloat.sim and the outputs come from it.

        ``mode="fast"``: the outputs come from sf's MX model (``matmul_wide_codes``), which equals the chip
        bit for bit, and a launch's cycles, bus reads and writes come from superfloat.sim, run once per launch
        shape (program and block count): they do not depend on the data (measured over 5 data sets, 2 Dec
        2026).  Every launch that is simulated (the first of each shape, and ``check_rate`` of the rest at
        random) is compared with the MX model bit for bit, and any difference raises ``SFDeviceError``.
        Exact cycles with the host simulator's speed: GPT-2, 256 tokens, 64 s instead of hours.

        ``race_check`` (default on): before each launch, prove that no two blocks write the same words and
        that no block reads words another block writes (``sf.kernels._races``); a plan that fails raises
        ``SFRaceError`` and never runs.  Two units writing one address is undefined behaviour on the chip.
        """
        if mode not in ("sim", "fast"):
            raise ValueError(f'mode must be "sim" or "fast", not {mode!r}')
        self.mode, self.check_rate, self.race_check = mode, float(check_rate), bool(race_check)
        self.last_proof = None             # the race check's summary for the last launch
        self._rng = np.random.default_rng(seed)
        self._cycles: dict = {}            # fast mode: (program, blocks) -> superfloat.sim's report for that shape
        self.version = version
        self.K = _kernels(gpu)
        if sim is None:
            from ._chipsim import _chip_class
            sim = _chip_class()(version)
        self.chip = sim
        self.report = Report()
        self.packed = packed               # "auto": even widths below sf16 (sf16 packed is slower); or True / False
        self._programs: dict = {}          # (gemv, Kp, unit, bits, packed) -> program

    def _packs(self, bits: int) -> bool:
        if self.packed == "auto":
            return bits % 2 == 0 and bits < 16
        if self.packed and bits % 2:
            raise SFUnsupportedError(f"packed weights need an even width, not sf{bits}")
        return bool(self.packed)

    @staticmethod
    def _one_block_fits(x_words: int, w_words: int, tm: int) -> bool:
        return _Window().fits([(x_words, True), (w_words, False), (tm * N, False), (tm * N, False)])

    def __call__(self, a, w, shift, bits: int = 16) -> np.ndarray:
        a, w = np.asarray(a, dtype=np.int64), np.asarray(w, dtype=np.int64)
        (M, K), (K2, Nc) = a.shape, w.shape
        if K != K2:
            raise ValueError(f"a is {a.shape} and w is {w.shape}")
        s = np.broadcast_to(np.asarray(shift, dtype=np.int64), (M, Nc))
        if s.size and (s.min() < -32 or s.max() > 31):
            raise ValueError("POP shifts are -32..31")
        unit, packed = unit_for(bits), self._packs(bits)
        lim = (1 << (bits - 1)) - 1
        for name, x in (("a", a), ("w", w)):
            if x.size and np.abs(x).max() > lim:
                raise ValueError(f"{name} holds a code outside sf{bits}'s +-{lim}")
        Kp = max(N, -(-K // N) * N)
        w_words = Kp * N * bits // 16 if packed else Kp * N
        # gemm (8 tokens a block) unless one block of it misses the 64K-word window: then gemv, one token a
        # block, which gives the same bits (an output depends only on its row, column and shift)
        gemv = M == 1 or not self._one_block_fits(Kp * N, w_words, N)
        if not self._one_block_fits(Kp, w_words, 1):
            raise SFUnsupportedError(f"one block of a {Kp}-deep matmul does not fit in the 64K-word window")
        tm = 1 if gemv else N
        Mp, Np = -(-M // tm) * tm, -(-Nc // N) * N
        A = np.zeros((Mp, Kp), np.int64); A[:M, :K] = a
        W = np.zeros((Kp, Np), np.int64); W[:K, :Nc] = w
        S = np.zeros((Mp, Np), np.int64); S[:M, :Nc] = s
        Aw, Ww = encode(A, bits), encode(W, bits)
        Kv = self.K
        key = (gemv, Kp, unit, bits, packed)
        if key not in self._programs:
            self._programs[key] = (Kv.gemv_program if gemv else Kv.gemm_program)(Kp, unit, bits, packed=packed)[0]
        prog = self._programs[key]
        self.report = Report("gemv" if gemv else "gemm", packed=packed, fallback=gemv and M > 1)
        x_words = Kp * tm
        out = np.zeros((Mp, Np), np.int64)
        ref = None                                                 # fast mode: the MX model's answer, padded
        slots = (np.arange(tm)[:, None] << 8)                      # POP operand: slot t << 8 | (shift & 63)
        if gemv:      # tokens share a column tile's weights within a launch (weights are 8x a token's words)
            blocks = [(m0, n0) for n0 in range(0, Np, N) for m0 in range(0, Mp, tm)]
        else:
            blocks = [(m0, n0) for m0 in range(0, Mp, tm) for n0 in range(0, Np, N)]
        i = 0
        while i < len(blocks):
            win, wbase, xbase, placed, regions = _Window(), {}, {}, [], []
            while i < len(blocks) and win.blocks < MAX_BLOCKS:
                m0, n0 = blocks[i]
                need = ([(x_words, True)] if m0 not in xbase else []) + \
                       ([(w_words, False)] if n0 not in wbase else []) + [(tm * N, False)] * 2   # POP operands, outputs
                if not win.fits(need):
                    break
                if m0 not in xbase:                       # x first: low addresses, never across 0x8000
                    xbase[m0] = xb = win.alloc(x_words, no_cross=True)
                    win.put(xb, Aw[m0] if gemv else act_words(Aw[m0:m0 + N]))
                if n0 not in wbase:
                    wbase[n0] = wb = win.alloc(w_words)
                    win.put(wb, weight_words(Ww[:, n0:n0 + N], bits, packed))
                sb, yb = win.alloc(tm * N), win.alloc(tm * N)
                win.put(sb, ((S[m0:m0 + tm, n0:n0 + N] & 63) | slots).reshape(-1))
                win.put(4 * win.blocks, [xbase[m0], wbase[n0], yb, sb])
                regions.append((win.blocks, xbase[m0], x_words, wbase[n0], w_words, sb, yb, tm * N))
                win.blocks += 1
                placed.append((m0, n0, yb))
                i += 1
            if not placed:
                raise SFUnsupportedError(f"one block of a {Kp}-deep matmul does not fit in the 64K-word window")
            if self.race_check:
                self.last_proof = _races.check(window_plan(regions), target="v4.9.2")
            if self.mode == "sim":
                self._launch(prog, win)
                mem = self.chip.memory()
                for m0, n0, yb in placed:
                    out[m0:m0 + tm, n0:n0 + N] = decode(mem[yb:yb + tm * N], bits).reshape(tm, N)
                continue
            if ref is None:
                from .. import _linalg
                from .._format import FORMATS
                ref = _linalg.matmul_wide_codes(FORMATS[bits], A, W, S, self.version)[0]
            shape = (tuple(prog), win.blocks)
            if shape not in self._cycles or self._rng.random() < self.check_rate:
                self._launch(prog, win)
                self._cycles[shape] = self.report.launches[-1]
                mem = self.chip.memory()
                for m0, n0, yb in placed:
                    got = decode(mem[yb:yb + tm * N], bits).reshape(tm, N)
                    want = ref[m0:m0 + tm, n0:n0 + N]
                    if not np.array_equal(got, want):
                        raise SFDeviceError(f"fast mode check: superfloat.sim differs from the MX model in "
                                            f"{int((got != want).sum())} of {got.size} outputs (sf{bits}, K={Kp})")
            else:
                self.report.launches.append(self._cycles[shape])
            for m0, n0, yb in placed:
                out[m0:m0 + tm, n0:n0 + N] = ref[m0:m0 + tm, n0:n0 + N]
        return out[:M, :Nc]

    def _launch(self, prog, win) -> None:
        chip = self.chip
        chip.chip_reset()
        chip.load_program(prog)
        chip.load_data(win.words[:win.top].astype(np.uint16).tolist(), base=0)
        self.report.launches.append(chip.launch(N * win.blocks))
        self.report.simulated += 1


def window_plan(regions) -> "_races.LaunchPlan":
    """One launch's race plan: each block reads its table entry, x, weights and POP operands, writes its outputs.

    ``regions``: (block, x base, x words, weight base, weight words, POP base, output base, words per block).
    Blocks are the units: any two may run at once on different tiles, and tiles cannot sync.
    """
    plan = _races.LaunchPlan()
    for b, xb, xw, wb, ww, sb, yb, n in regions:
        unit = f"block {b}"
        plan.read(unit, 4 * b, 4, "table entry").read(unit, xb, xw, "x").read(unit, wb, ww, "weights")
        plan.read(unit, sb, n, "POP operands").write(unit, yb, n, "outputs")
    return plan


def library(mm: ChipMatmul | None = None, check: bool = False) -> dict:
    """The ops ``HardwareAtreides.attach_library`` takes: ``matmul_wide`` on ``mm``.

        HardwareAtreides.attach_library(library(check=True))
        sf.matmul(a, b, accumulate="wide", shift=s)       # a, b on device="atreides-hw": runs on the chip

    Batched operands run one 2-D matmul per batch element (``mm.report`` then
    holds all their launches).  ``check=True``
    also computes every call on the host MX model and raises
    ``SFDeviceError`` if a single output differs (a bring-up check; it
    doubles the work).  The chip has no event flags, so none are returned:
    the runtime counts outputs at +-max, or recomputes the events with
    ``sf.config(status="replay")``.
    """
    mm = mm or ChipMatmul()

    def matmul_wide(fmt, a, b, shift=0, mx=None):
        from .. import _linalg
        from .._errors import SFDeviceError
        if mx is not None and _linalg.mx_version(mx) != "v4.9.2":
            raise SFUnsupportedError(f"the chip model is v4.9.2; this launch asks for MX {mx}")
        a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
        batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        shape = batch + (a.shape[-2], b.shape[-1])
        s = np.broadcast_to(np.asarray(shift, dtype=np.int64), shape)
        A, B = np.broadcast_to(a, batch + a.shape[-2:]), np.broadcast_to(b, batch + b.shape[-2:])
        out = np.zeros(shape, np.int64)
        total = Report()
        for idx in np.ndindex(*batch):
            out[idx] = mm(A[idx], B[idx], s[idx], fmt.bits)
            total.kernel = mm.report.kernel
            total.launches += mm.report.launches
            total.simulated += mm.report.simulated
            total.packed, total.fallback = mm.report.packed, total.fallback or mm.report.fallback
        mm.report = total                              # every batch element's launches
        if check:
            ref, _ = _linalg.matmul_wide_codes(fmt, a, b, s, "v4.9.2")
            if not np.array_equal(out, ref):
                raise SFDeviceError(f"chip matmul_wide differs from the host MX model in "
                                    f"{int((out != ref).sum())} of {out.size} outputs")
        return out

    return {"matmul_wide": matmul_wide}
