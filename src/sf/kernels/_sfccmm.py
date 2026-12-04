"""matmul_wide on the chip through a compiled sf kernel (experiment: the sfcc compiler).

``sf.kernels._chipmm`` runs ``matmul_wide`` with Alosh's hand-written gemv / gemm
programs.  This module runs the same op as an ``@sf.jit`` kernel (``sf.dot(...,
accumulate="wide", shift=...)``, one shift per output), compiled by the
configured compiler (``SF_COMPILER``, or ``compiler=``) through
``AtreidesDriver`` and run on superfloat.sim, so a whole model can run on code
the compiler wrote.  ``library()`` gives the ops ``HardwareAtreides.attach_library``
takes, with the interface of ``_chipmm.library`` (``mm.report`` after each call).

The chip's data memory is 64K words: a matmul whose operands do not fit runs in
pieces (column blocks of the weights, row blocks of the activations).  Every
piece is an ordinary launch; an output depends only on its row, its column and
its shift, so the pieces give the same bits as one big launch.
"""
from __future__ import annotations

import functools

import numpy as np

import sf

from .._errors import SFUnsupportedError
from .._format import FORMATS
from ._chipmm import Report

BM, BN = 8, 8                     # one program: 8 tokens x 8 columns (an MX tile)
WINDOW = 56_000                   # data words one launch may use (the parameter block and scratch sit above)


@sf.jit
def mm_wide_tile(a, b, s, out, N, K: sf.constexpr, BM: sf.constexpr, BN: sf.constexpr):
    """One 8 x 8 output tile per program.  The host pads M and N to whole tiles (as the hand-written
    programs' driver does), so there are no masks: padded rows and columns are computed and dropped."""
    rn = sf.program_id(0) * BN + sf.arange(0, BN)       # columns first: the long axis fills a launch
    rm = sf.program_id(1) * BM + sf.arange(0, BM)
    rk = sf.arange(0, K)
    x = sf.load(a + rm[:, None] * K + rk[None, :])
    y = sf.load(b + rk[:, None] * N + rn[None, :])
    sh = sf.load(s + rm[:, None] * N + rn[None, :])               # POP's shift, one per output
    sf.store(out + rm[:, None] * N + rn[None, :], sf.dot(x, y, accumulate="wide", shift=sh))


class SfccMatmul:
    """``mm(a, w, shift, bits) -> codes`` for 2-D code arrays, like ``_chipmm.ChipMatmul``."""

    def __init__(self, compiler: str | None = None, version: str = "v4.9.2", sim=None, mode: str = "sim",
                 check_rate: float = 0.01, cache_dir: str | None = None, seed: int = 0, runner=None) -> None:
        """``mode="sim"``: every piece runs on superfloat.sim.  ``mode="fast"`` (as ``ChipMatmul``): the first
        piece of each shape runs on superfloat.sim and its cycles stand for later pieces of that shape (the
        program has no data-dependent branches); a later piece's bits come from the host MX model, except a
        ``check_rate`` sample that runs on superfloat.sim too and must match.  ``cache_dir``: keep each
        simulated piece's result there (keyed by the compiler, the shape and the operand bytes), so a long
        full simulation can be resumed."""
        import random
        if mode not in ("sim", "fast"):
            raise ValueError(f"mode must be 'sim' or 'fast', not {mode!r}")
        self.mode, self.check_rate, self.cache_dir = mode, float(check_rate), cache_dir
        self._rng = random.Random(seed)
        self._cycles: dict = {}                         # fast mode: piece shape -> superfloat.sim's launch reports
        from ._chipsim import SuperfloatSimRunner
        from ._driver import AtreidesDriver
        if version != "v4.9.2":
            raise SFUnsupportedError(f"superfloat.sim models v4.9.2 only; asked for {version}")
        if runner is None:                              # ``runner``: any AtreidesDriver runner (e.g. the RTL's)
            runner = SuperfloatSimRunner(sim) if sim is not None else SuperfloatSimRunner()
        self._runner_kind = type(runner).__name__       # part of the cache key: RTL and model results apart
        self.driver = AtreidesDriver(runner=runner,
                                     target=f"atreides-{version}", compiler=compiler)
        self.report = Report(kernel="sfcc mm_wide_tile")

    def _pieces(self, M: int, K: int, N: int):
        """Row and column block sizes (whole tiles) whose a, w, shift and out fit WINDOW words: all the rows
        when they fit, then as many columns as the rest of the window holds."""
        rows = -(-M // BM) * BM
        while rows > BM and rows * K + K * BN + 2 * rows * BN > WINDOW:
            rows = max(BM, (rows // 2) // BM * BM)
        cols = (WINDOW - rows * K) // (K + 2 * rows) // BN * BN
        if cols < BN:
            raise SFUnsupportedError(f"a {K}-deep matmul tile does not fit the chip's data memory")
        return rows, min(cols, -(-N // BN) * BN)

    def __call__(self, a, w, shift, bits: int = 16) -> np.ndarray:
        from ._runtime import HardwareAtreides
        a, w = np.asarray(a, dtype=np.int64), np.asarray(w, dtype=np.int64)
        (M, K), (K2, N) = a.shape, w.shape
        if K != K2:
            raise ValueError(f"a is {a.shape} and w is {w.shape}")
        s = np.broadcast_to(np.asarray(shift, dtype=np.int64), (M, N))
        fmt = FORMATS[bits]
        rows, cols = self._pieces(M, K, N)
        out = np.zeros((M, N), np.int64)
        self.report = Report(kernel="sfcc mm_wide_tile")
        import dataclasses

        from .._device import get_device
        dev = get_device("atreides-hw")
        old, old_limits, own = HardwareAtreides._driver, dev.limits, "limits" in vars(dev)
        HardwareAtreides.attach(self.driver)
        # sf's front end caps a block value at max_tile elements; an 8 x K activation tile of a deep layer
        # (GPT-2's 3072) is over it, and splitting K would change the bits (one MX accumulator per output).
        # The compiler streams K through the MX engine 8 at a time, so these launches lift the cap
        # (experiment: a decision for sf's owners)
        dev.limits = dataclasses.replace(old_limits, max_tile=max(old_limits.max_tile, BM * K, K * BN))
        try:
            for r0 in range(0, M, rows):
                for c0 in range(0, N, cols):
                    m, n = min(rows, M - r0), min(cols, N - c0)
                    mp, np_ = -(-m // BM) * BM, -(-n // BN) * BN     # padded to whole tiles
                    Ap = np.zeros((mp, K), np.int64); Ap[:m] = a[r0:r0 + m]
                    Wp = np.zeros((K, np_), np.int64); Wp[:, :n] = w[:, c0:c0 + n]
                    Sp = np.zeros((mp, np_), np.int64); Sp[:m, :n] = s[r0:r0 + m, c0:c0 + n]
                    A = sf.from_codes(Ap.reshape(-1), fmt, device="atreides-hw")
                    W = sf.from_codes(Wp.reshape(-1), fmt, device="atreides-hw")
                    O = sf.zeros(mp * np_, dtype=fmt, device="atreides-hw")
                    shape = (K, mp, np_, bits)
                    if self.mode == "fast" and shape in self._cycles and self._rng.random() >= self.check_rate:
                        from .. import _linalg
                        piece, _ = _linalg.matmul_wide_codes(fmt, Ap, Wp, Sp, "v4.9.2")
                        out[r0:r0 + m, c0:c0 + n] = piece[:m, :n]
                        self.report.launches += [dict(r) for r in self._cycles[shape]]
                        continue
                    got = self._cached(shape, Ap, Wp, Sp)
                    if got is None:
                        with sf.errstate(all="ignore"):
                            mm_wide_tile[(np_ // BN, mp // BM)](A, W, Sp.reshape(-1), O, np_, K=K, BM=BM, BN=BN)
                        got = (np.asarray(O.codes).reshape(mp, np_), [dict(r) for r in self.driver.runner.launches])
                        self._store(shape, Ap, Wp, Sp, got)
                    piece, reports = got
                    if self.mode == "fast" and shape in self._cycles:
                        from .. import _linalg
                        from .._errors import SFDeviceError
                        ref, _ = _linalg.matmul_wide_codes(fmt, Ap, Wp, Sp, "v4.9.2")
                        if not np.array_equal(piece, ref):
                            raise SFDeviceError(f"a sampled compiled piece {shape} differs from the host MX model")
                    self._cycles.setdefault(shape, reports)
                    out[r0:r0 + m, c0:c0 + n] = piece[:m, :n]
                    self.report.launches += reports
                    self.report.simulated += len(reports)
        finally:
            HardwareAtreides._driver = old
            if own:
                dev.limits = old_limits
            else:
                del dev.limits                            # back to the class's Limits()
        return out


    def _key(self, shape, *arrays) -> str:
        import hashlib
        h = hashlib.sha256(repr((shape, self.driver.target, self._runner_kind,
                                 _compiler_version(self.driver.compiler))).encode())
        for x in arrays:
            h.update(np.ascontiguousarray(x, dtype=np.int64).tobytes())
        return h.hexdigest()[:32]

    def _cached(self, shape, *arrays):
        if not self.cache_dir:
            return None
        import os
        import pickle
        f = os.path.join(self.cache_dir, self._key(shape, *arrays) + ".pkl")
        if not os.path.exists(f):
            return None
        with open(f, "rb") as fh:
            return pickle.load(fh)

    def _store(self, shape, Ap, Wp, Sp, got) -> None:
        if not self.cache_dir:
            return
        import os
        import pickle
        os.makedirs(self.cache_dir, exist_ok=True)
        f = os.path.join(self.cache_dir, self._key(shape, Ap, Wp, Sp) + ".pkl")
        with open(f + ".tmp", "wb") as fh:
            pickle.dump(got, fh)
        os.replace(f + ".tmp", f)


@functools.lru_cache(maxsize=None)
def _compiler_version(compiler) -> str:
    """The compiler's --version line (part of the cache key: a new compiler never reuses old results)."""
    import os
    import subprocess
    cmd = compiler or os.environ.get("SF_COMPILER", "superfloat-compile")
    try:
        return subprocess.run([cmd, "--version"], capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:  # noqa: BLE001
        return cmd


def library(mm: SfccMatmul | None = None, check: bool = False) -> dict:
    """``{"matmul_wide": fn}`` for ``HardwareAtreides.attach_library``, as ``_chipmm.library`` but on
    compiled kernels.  ``check=True`` compares every call with the host MX model."""
    mm = mm or SfccMatmul()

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
        total = Report(kernel="sfcc mm_wide_tile")
        for idx in np.ndindex(*batch):
            out[idx] = mm(A[idx], B[idx], s[idx], fmt.bits)
            total.launches += mm.report.launches
            total.simulated += mm.report.simulated
        mm.report = total
        if check:
            ref, _ = _linalg.matmul_wide_codes(fmt, a, b, s, "v4.9.2")
            if not np.array_equal(out, ref):
                raise SFDeviceError(f"compiled matmul_wide differs from the host MX model in "
                                    f"{int((out != ref).sum())} of {out.size} outputs")
        return out

    return {"matmul_wide": matmul_wide}
