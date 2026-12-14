"""tools/check_compiler.py: each kind of compiler problem is reported at the right stage.

Skipped unless superfloat.sim is importable (see tests/test_chipsim.py).  Uses the stand-in compiler.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("superfloat_sim")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_compiler as CC  # noqa: E402

AXPY = ROOT / "examples" / "sfir" / "axpy"
LAUNCH = json.dumps({"lanes_per_program": 8, "threads_per_program": 8})


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_COMPILE_LAUNCH", LAUNCH)
    monkeypatch.setattr(CC.D, "_CACHE_DIR", str(tmp_path / "cache"))
    return CC.FAKE


def _check(folder, compiler):
    return CC.check_one(folder, compiler, CC.D.DEFAULT_TARGET, None)


def test_a_correct_compile_passes_all_six_stages(fake):
    r = _check(AXPY, fake)
    assert r["passed"], r
    assert r["outputs_wrong"] == 0 and r["outputs_checked"] == 20 and r["cycles"] > 0


def test_a_compiler_error_stops_at_compile(fake, monkeypatch):
    monkeypatch.setenv("FAKE_COMPILE_FAIL", "1")
    r = _check(AXPY, fake)
    assert not r["passed"] and r["failed_stage"] == "compile"


def test_a_kernel_for_another_target_stops_at_kernel(fake, monkeypatch):
    monkeypatch.setenv("FAKE_COMPILE_WRONG_TARGET", "atreides-v4.8.1")
    r = _check(AXPY, fake)
    assert not r["passed"] and r["failed_stage"] in ("compile", "kernel"), r


def test_wrong_bits_stop_at_bits(fake, tmp_path):
    folder = tmp_path / "axpy"
    shutil.copytree(AXPY, folder)
    exp = json.loads((folder / "expected.json").read_text())
    exp["outputs"]["out_ptr"]["codes"][3] += 1                  # one code off by one
    (folder / "expected.json").write_text(json.dumps(exp))
    r = _check(folder, fake)
    assert not r["passed"] and r["failed_stage"] == "bits" and r["outputs_wrong"] == 1


def test_a_missing_compiler_is_reported_not_raised(tmp_path, monkeypatch):
    monkeypatch.setattr(CC.D, "_CACHE_DIR", str(tmp_path / "cache"))
    r = _check(AXPY, "no-such-superfloat-compile")
    assert not r["passed"] and r["failed_stage"] == "compile" and "not installed" in r["error"]


def test_the_command_line_self_test_passes():
    assert CC.main(["--fake"]) == 0


def test_no_sim_writes_a_run_file_that_superfloat_sim_then_passes(fake, tmp_path):
    from sf.kernels import _driver as D
    from sf.kernels._chipsim import SuperfloatSimRunner
    r = CC.check_one(AXPY, fake, D.DEFAULT_TARGET, None, no_sim=str(tmp_path / "runs"))
    assert r.get("planned_only") and not r["passed"], r
    run = json.loads(Path(r["run_file"]).read_text())
    assert D.check_dump(run, SuperfloatSimRunner()(D.from_run_file(run))) == []
