"""sft.run_on_chip: one call, bit-identical to the host emulation, with a report of what ran where.

Skipped unless superfloat.sim is importable and SUPERFLOAT_GPU points at a superfloat.gpu checkout.
"""
from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("superfloat_sim")
if not os.environ.get("SUPERFLOAT_GPU"):
    pytest.skip("needs a superfloat.gpu checkout (SUPERFLOAT_GPU)", allow_module_level=True)

import sf  # noqa: E402
import sf.torch as sft  # noqa: E402
from sf.kernels._runtime import HardwareAtreides  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(n_layer=2, n_embd=64, n_head=2, vocab_size=96, n_positions=32)
    model = sft.convert(transformers.GPT2LMHeadModel(cfg).eval(), dtype="sf16", accumulate="wide")
    ids = torch.randint(0, 96, (1, 12))
    with torch.no_grad():
        host = model(ids).logits
    return model, ids, host


def test_fast_mode_is_bit_identical_to_the_host(tiny):
    model, ids, host = tiny
    out, rep = sft.run_on_chip(model, ids)
    assert torch.equal(out.logits, host)
    assert rep.mode == "fast" and rep.calls >= 13 and rep.cycles > 0 and rep.macs > 0
    assert 0 < rep.simulated < rep.launches
    assert rep.tokens == 12 and rep.tokens_per_second > 0
    assert rep.graph["on_chip"] > 0 and rep.graph["host_emulated"] == 0
    assert rep.host_ops.get("add", 0) > 0                     # the bias adds: host by design, and reported
    assert "cycles" in str(rep) and "pin bus" in str(rep)


def test_full_simulation_gives_the_same_bits_and_cycles(tiny):
    model, ids, host = tiny
    fast_out, fast = sft.run_on_chip(model, ids)
    sim_out, full = sft.run_on_chip(model, ids, mode="sim")
    assert torch.equal(sim_out.logits, host) and torch.equal(fast_out.logits, host)
    assert full.cycles == fast.cycles and full.launches == fast.launches
    assert full.simulated == full.launches


def test_state_is_restored(tiny):
    model, ids, _ = tiny
    HardwareAtreides.host_fallbacks.clear()
    HardwareAtreides.host_fallbacks["matmul"] = 3
    old = HardwareAtreides._library
    sft.run_on_chip(model, ids)
    assert HardwareAtreides._library is old
    assert HardwareAtreides.host_fallbacks == {"matmul": 3}
    HardwareAtreides.host_fallbacks.clear()


def test_an_unconverted_model_is_refused():
    cfg = transformers.GPT2Config(n_layer=1, n_embd=32, n_head=2, vocab_size=64, n_positions=16)
    plain = transformers.GPT2LMHeadModel(cfg).eval()
    with pytest.raises(sf.SFUnsupportedError, match="accumulate=\"wide\""):
        sft.run_on_chip(plain, torch.zeros((1, 4), dtype=torch.long))
    chain = sft.convert(transformers.GPT2LMHeadModel(cfg).eval(), dtype="sf16")      # FMA chain, not the MX engine
    with pytest.raises(sf.SFUnsupportedError):
        sft.run_on_chip(chain, torch.zeros((1, 4), dtype=torch.long))
