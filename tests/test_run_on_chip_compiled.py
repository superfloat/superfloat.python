"""run_on_chip(kernels="compiled"): matmul_wide as an sf kernel compiled by SF_COMPILER (experiment: sfcc), run
on superfloat.sim.  Every result must have the host emulation's bits.

Skipped unless superfloat.sim is importable and SF_COMPILER names a compiler.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("superfloat_sim")
if not os.environ.get("SF_COMPILER"):
    pytest.skip("needs a compiler (SF_COMPILER)", allow_module_level=True)

import sf  # noqa: E402
from sf import _linalg  # noqa: E402
from sf._format import FORMATS  # noqa: E402
from sf.kernels import _sfccmm  # noqa: E402


@pytest.mark.parametrize("M,K,N", [(1, 8, 8), (3, 13, 5), (9, 64, 17), (12, 40, 96), (2, 200, 24),
                                   (20, 300, 200)])
def test_library_matches_the_host(M, K, N):
    rng = np.random.default_rng(M * 1000 + K + N)
    a = rng.integers(-32767, 32768, (M, K))
    b = rng.integers(-32767, 32768, (K, N))
    s = rng.integers(-32, 32, (M, N))                               # every POP shift, negative ones included
    mm = _sfccmm.SfccMatmul()
    out = _sfccmm.library(mm)["matmul_wide"](FORMATS[16], a, b, s)
    ref, _ = _linalg.matmul_wide_codes(FORMATS[16], a, b, s, "v4.9.2")
    assert np.array_equal(out, ref)
    assert mm.report.cycles > 0 and mm.report.simulated == len(mm.report.launches)


def test_batched_and_broadcast_shift():
    rng = np.random.default_rng(5)
    a = rng.integers(-3000, 3000, (2, 3, 5, 16))
    b = rng.integers(-3000, 3000, (16, 8))
    out = _sfccmm.library()["matmul_wide"](FORMATS[16], a, b, -2)
    ref, _ = _linalg.matmul_wide_codes(FORMATS[16], a, b, -2, "v4.9.2")
    assert np.array_equal(out, ref)


def test_pieces_fit_the_data_memory():
    mm = _sfccmm.SfccMatmul()
    rows, cols = mm._pieces(128, 768, 2304)                         # a GPT-2 small layer
    assert rows * 768 + 768 * cols + 2 * rows * cols <= _sfccmm.WINDOW and rows % 8 == 0 and cols % 8 == 0


def test_gpt2_tiny_runs_on_compiled_kernels_bit_identical():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import sf.torch as sft
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(n_layer=2, n_embd=64, n_head=2, vocab_size=96, n_positions=32)
    model = sft.convert(transformers.GPT2LMHeadModel(cfg).eval(), dtype="sf16", accumulate="wide")
    ids = torch.randint(0, 96, (1, 12))
    with torch.no_grad():
        host = model(ids).logits
    out, rep = sft.run_on_chip(model, ids, kernels="compiled")
    assert torch.equal(out.logits, host)
    assert rep.calls >= 13 and rep.cycles > 0 and rep.simulated == rep.launches
    assert rep.graph["on_chip"] > 0 and rep.graph["host_emulated"] == 0


def test_unknown_kernels_choice():
    torch = pytest.importorskip("torch")
    import sf.torch as sft
    with pytest.raises(ValueError, match="hand"):
        sft.run_on_chip(torch.nn.Linear(2, 2), torch.zeros(1, 2), kernels="mine")
