"""atreides-hw never runs a built-in op on the host without saying so (sf.config hw_fallback)."""
from __future__ import annotations

import numpy as np
import pytest

import sf
import sf.kernels  # noqa: F401  (registers atreides-hw)
from sf.kernels._runtime import HardwareAtreides


@pytest.fixture
def detached():
    old, HardwareAtreides._library = HardwareAtreides._library, None
    HardwareAtreides.host_fallbacks.clear()
    yield
    HardwareAtreides._library = old
    HardwareAtreides.host_fallbacks.clear()


def _mm():
    a = sf.from_codes(np.full((8, 8), 1000), sf.sf16, device="atreides-hw")
    return sf.matmul(a, a, accumulate="wide")


def test_default_warns_and_still_gives_the_chip_bits(detached):
    host = sf.from_codes(np.full((8, 8), 1000), sf.sf16, device="atreides")
    with pytest.warns(sf.SFHostFallbackWarning, match="no chip program for 'matmul_wide'"):
        got = _mm()
    assert np.array_equal(got.codes, sf.matmul(host, host, accumulate="wide").codes)
    assert got.device == "atreides-hw"
    assert HardwareAtreides.host_fallbacks == {"matmul_wide": 1}


def test_raise_refuses(detached):
    with sf.config(hw_fallback="raise"), pytest.raises(sf.SFDeviceError, match="no chip program"):
        _mm()
    assert HardwareAtreides.host_fallbacks == {}


def test_ignore_is_silent_but_still_counted(detached):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with sf.config(hw_fallback="ignore"):
            _mm()
    assert HardwareAtreides.host_fallbacks == {"matmul_wide": 1}


def test_an_attached_program_is_not_a_fallback(detached):
    calls = []

    def fake(fmt, a, b, shift=0, mx=None):
        calls.append(a.shape)
        from sf import _linalg
        return _linalg.matmul_wide_codes(fmt, a, b, shift, "v4.9.2")[0]

    HardwareAtreides._library = {"matmul_wide": fake}
    _mm()                                                 # no warning (warnings are errors in this suite)
    assert calls and HardwareAtreides.host_fallbacks == {}


def test_bad_policy_is_refused():
    with pytest.raises(ValueError):
        sf.config(hw_fallback="maybe")
