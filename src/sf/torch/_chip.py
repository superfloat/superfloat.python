"""``sft.run_on_chip``: run a converted model on the chip model, in one call, and say what ran where.

    import sf.torch as sft
    model = sft.convert(model, "sf16", accumulate="wide")
    out, report = sft.run_on_chip(model, input_ids)        # superfloat.sim, fast mode
    print(report)                                          # cycles, launches, time at 50 MHz, what ran on the host

Every wide matmul (linear layers, attention scores and P.V, the LM head) runs through the chip's own gemm / gemv
programs on superfloat.sim, Superfloat's cycle-accurate, RTL-lockstepped model of Atreides v4.9.2.  Everything
else (embedding, the bias and residual adds, norms, softmax, GELU / SiLU) runs on the host, as in Alosh's own
GPT-2 split; the report counts it.  The output is bit-identical to the eager host emulation (``model(...)``).

``mode="fast"`` (default) runs each launch shape once on superfloat.sim and takes the bits of the rest from sf's MX
model, checking a random 1% against the simulator too: exact cycles, minutes instead of hours.  ``mode="sim"``
runs every launch on superfloat.sim.

Needs superfloat.sim importable (Superfloat's private SDK: build it and put its ``python/`` folder on
``PYTHONPATH``) and the chip's matmul programs (a superfloat.gpu checkout: ``SUPERFLOAT_GPU`` or ``gpu=``).
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch

from .._errors import SFUnsupportedError

BUS_NOTE = ("Atreides v4.9.2 has no on-chip memory for tensors: every weight and activation crosses the 16-bit "
            "pin bus (about 7.7 cycles a word), so these cycles are bus-bound, not compute-bound.")


@dataclass
class ChipReport:
    """What one ``run_on_chip`` call did on the chip model."""
    target: str = "superfloat.sim"
    version: str = "v4.9.2"
    mode: str = "fast"
    calls: int = 0                       # chip matmul calls (a redo window is its own call)
    launches: int = 0                    # START-to-DONE launches on the chip
    simulated: int = 0                   # launches that really ran on superfloat.sim (fast mode: fewer)
    cycles: int = 0
    macs: int = 0                        # multiply-accumulates issued to the chip, padding excluded
    clock_hz: float = 50e6
    tokens: int | None = None
    wall_seconds: float = 0.0
    by_shape: list = field(default_factory=list)      # one dict per (bits, M, K, N) matmul shape
    host_ops: dict = field(default_factory=dict)      # built-in ops that ran on the host emulation: op -> calls
    graph: dict = field(default_factory=dict)         # torch.compile's coverage: on chip / host / other ops

    @property
    def chip_seconds(self) -> float:
        """Time on the chip at ``clock_hz`` (matmuls only; host work and launch overheads off chip excluded)."""
        return self.cycles / self.clock_hz

    @property
    def cycles_per_mac(self) -> float:
        return self.cycles / self.macs if self.macs else float("nan")

    @property
    def tokens_per_second(self) -> float | None:
        return self.tokens / self.chip_seconds if self.tokens and self.cycles else None

    def __str__(self) -> str:
        lines = [f"ChipReport: {self.target} {self.version}, mode {self.mode!r}",
                 f"  {self.calls} chip calls, {self.launches:,} launches ({self.simulated:,} simulated), "
                 f"{self.cycles:,} cycles, {self.macs:,} MACs ({self.cycles_per_mac:.2f} cycles/MAC)",
                 f"  {self.chip_seconds:,.2f} s on the chip at {self.clock_hz / 1e6:g} MHz"
                 + (f" for {self.tokens} tokens: {self.tokens_per_second:.3f} tokens/s" if self.tokens else "")]
        if self.graph:
            g = self.graph
            lines.append(f"  graph: {g['on_chip']} SF ops sent to the chip, {g['host_emulated']} host-emulated, "
                         f"{g['other']} other ops on the host, {g['unconverted']} float linear algebra not converted")
        if self.host_ops:
            lines.append("  on the host emulation (no chip program): "
                         + ", ".join(f"{op} x{n}" for op, n in sorted(self.host_ops.items())))
        top = sorted(self.by_shape, key=lambda r: -r["cycles"])[:5]
        if top:
            lines.append("  largest shapes:")
            lines += [f"    sf{r['bits']} {r['M']}x{r['K']} @ {r['K']}x{r['N']} ({r['kernel']}"
                      + (", packed" if r["packed"] else "") + (", gemv fallback" if r["fallback"] else "")
                      + f"): {r['calls']} calls, {r['cycles']:,} cycles, {r['cycles'] / r['macs']:.2f} cycles/MAC"
                      for r in top]
        lines.append("  " + BUS_NOTE)
        return "\n".join(lines)


def _is_wide(model: torch.nn.Module) -> bool:
    return any(getattr(getattr(m, "sf", None), "accumulate", None) == "wide" for m in model.modules())


def _guess_tokens(args) -> int | None:
    x = args[0] if args else None
    if isinstance(x, torch.Tensor) and not x.is_floating_point() and x.dim() in (1, 2):
        return int(x.numel())
    return None


def run_on_chip(model: torch.nn.Module, *args, mode: str = "fast", clock_hz: float = 50e6,
                tokens: int | None = None, gpu: str | None = None, sim=None, check_rate: float = 0.01,
                version: str = "v4.9.2", kernels: str = "hand", compiler: str | None = None, **kwargs):
    """Run ``model(*args, **kwargs)`` with every wide matmul on the chip model.  Returns ``(output, ChipReport)``.

    ``model`` must be converted with ``accumulate="wide"`` (``sft.convert(model, "sf16", accumulate="wide")``).
    ``tokens`` (default: the element count of an integer first argument, such as ``input_ids``) sets the
    report's tokens/s.  ``clock_hz``: the chip clock the time is reported at (default 50 MHz).  ``gpu``: a superfloat.gpu checkout (default ``$SUPERFLOAT_GPU``); ``sim``: a superfloat.sim
    ``Chip`` to use.  Inference only (no gradients).  The chip library is detached again on return.
    ``kernels``: ``"hand"`` (the chip's hand-written gemv / gemm programs) or ``"compiled"`` (an sf kernel
    compiled by ``compiler``, default ``$SF_COMPILER``; every launch simulated; experiment).
    """
    import sf
    from ..kernels import _chipmm
    from ..kernels._runtime import HardwareAtreides
    from . import _backend

    if kernels not in ("hand", "compiled"):
        raise ValueError(f"kernels must be 'hand' or 'compiled', not {kernels!r}")
    if not _is_wide(model):
        raise SFUnsupportedError("run_on_chip needs a model converted for the chip's MX engine: "
                                 "sft.convert(model, \"sf16\", accumulate=\"wide\")")
    if kernels == "compiled":
        from ..kernels import _sfccmm
        mm = _sfccmm.SfccMatmul(compiler=compiler, version=version, sim=sim, mode=mode, check_rate=check_rate)
        inner = _sfccmm.library(mm)["matmul_wide"]
    else:
        mm = _chipmm.ChipMatmul(gpu=gpu, sim=sim, version=version, mode=mode, check_rate=check_rate)
        inner = _chipmm.library(mm)["matmul_wide"]
    rep = ChipReport(version=version, mode=mode, clock_hz=float(clock_hz),
                     tokens=tokens if tokens is not None else _guess_tokens(args))
    shapes: dict = {}

    def counted(fmt, a, b, shift=0, mx=None):
        out = inner(fmt, a, b, shift, mx)
        r = mm.report
        batch = int(np.prod(np.broadcast_shapes(np.shape(a)[:-2], np.shape(b)[:-2]) or (1,)))
        M, K, Nc = np.shape(a)[-2], np.shape(a)[-1], np.shape(b)[-1]
        macs = batch * M * K * Nc
        rep.calls += 1
        rep.launches += len(r.launches)
        rep.simulated += r.simulated
        rep.cycles += r.cycles
        rep.macs += macs
        key = (fmt.bits, M, K, Nc, r.kernel, r.packed, r.fallback)
        s = shapes.setdefault(key, dict(bits=fmt.bits, M=M, K=K, N=Nc, kernel=r.kernel, packed=r.packed,
                                        fallback=r.fallback, calls=0, launches=0, cycles=0, macs=0))
        s["calls"] += 1
        s["launches"] += len(r.launches)
        s["cycles"] += r.cycles
        s["macs"] += macs
        return out

    old_lib = HardwareAtreides._library
    old_fallbacks = dict(HardwareAtreides.host_fallbacks)
    HardwareAtreides.host_fallbacks.clear()
    first_graph = len(_backend.compile_reports())
    t = time.time()
    try:
        HardwareAtreides.attach_library({"matmul_wide": counted})
        torch._dynamo.reset()
        with torch.no_grad(), sf.config(default_device="atreides-hw", preflight="ignore", hw_fallback="ignore"):
            out = torch.compile(model, backend="superfloat")(*args, **kwargs)
    finally:
        HardwareAtreides.attach_library(old_lib)
        rep.host_ops = dict(HardwareAtreides.host_fallbacks)
        HardwareAtreides.host_fallbacks.clear()
        HardwareAtreides.host_fallbacks.update(old_fallbacks)
    rep.wall_seconds = time.time() - t
    rep.by_shape = list(shapes.values())
    graphs = _backend.compile_reports()[first_graph:]
    rep.graph = dict(graphs=len(graphs),
                     on_chip=sum(len(g.on_device) for g in graphs),
                     host_emulated=sum(len(g.host_emulated) for g in graphs),
                     other=sum(len(g.cpu) for g in graphs),
                     unconverted=sum(len(g.unconverted) for g in graphs))
    return out, rep
