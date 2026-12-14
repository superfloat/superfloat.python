"""Check superfloat-compile end to end: SF IR JSON -> compiler -> kernel file -> driver -> superfloat.sim -> bits.

    python tools/check_compiler.py --compiler "superfloat-compile"        # every kernel in examples/sfir/
    python tools/check_compiler.py --compiler ./build/superfloat-compile --only axpy,add
    python tools/check_compiler.py --fake                                 # self-test with the stand-in compiler
    python tools/check_compiler.py --compiler "superfloat-compile" --no-sim runs/   # no superfloat.sim here:
                    # stages 1 to 4, then one run file per kernel for someone with superfloat.sim to run:
                    #   python tools/make_chip_run.py --sim runs/<kernel>.run.json

For each example (examples/sfir/<name>/: kernel.sfir.json, inputs.json, expected.json) it runs six stages and
stops at the first that fails:

  1. sfir      the SF IR file passes tools/check_sfir.py's checks (spec/ops.json)
  2. compile   the compiler turns it into a kernel file (exit code 0, JSON on stdout)
  3. kernel    the driver accepts the kernel file: format "atreides-kernel" 0.1 to 0.3, the right target,
               at most 512 program words, a parameter block and launch rule it can read
  4. plan      the driver lays out memory and launches for the example's inputs and grid
  5. run       superfloat.sim (Atreides v4.9.2, cycle-accurate) runs every launch to DONE
  6. bits      every output code equals expected.json (sf's host reference), bit for bit

A kernel passes only if all six do.  With --no-sim the last two stages are left to whoever has superfloat.sim:
each kernel that gets through stage 4 is written as a run file (program, memory, launches, expected words).  Exit code 0 when every kernel passes.  --json FILE writes the
results for CI.  Needs superfloat.sim importable (its python/ folder on PYTHONPATH, built for this
Python).  The compiler is called as agreed on 22 Nov: `<cmd> --target=<target>`, SF IR on stdin,
kernel file on stdout, errors as `file:line: error: ...` on stderr.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from sf.kernels import _driver as D  # noqa: E402
from sf.kernels._ir import KernelIR  # noqa: E402

FAKE = f"{shlex.quote(sys.executable)} {shlex.quote(str(ROOT / 'tests' / 'fake_superfloat_compile.py'))}"
STAGES = ("sfir", "compile", "kernel", "plan", "run", "bits")


def _inputs(spec: dict):
    """inputs.json -> (buffers, scalars) as the runtime hands them to a driver."""
    buffers, scalars = {}, {}
    for a in spec["args"]:
        if a["kind"] == "ptr":
            buffers[a["name"]] = np.array(a["codes"] if "codes" in a else a["values"], dtype=np.int64)
        elif a["kind"] == "sf":
            scalars[a["name"]] = int(a["code"])
        else:
            scalars[a["name"]] = int(a["value"])
    return buffers, scalars


class _Planned(Exception):
    """Raised by the --no-sim runner once the run file is written."""


def check_one(folder: Path, compiler: str, target: str, cache: str, no_sim: str | None = None) -> dict:
    name = folder.name
    res = {"kernel": name, "passed": False, "failed_stage": None, "error": None,
           "program_words": None, "launches": None, "cycles": None, "outputs_checked": 0, "outputs_wrong": None}
    stage = "sfir"
    try:
        text = (folder / "kernel.sfir.json").read_text()
        import check_sfir                                   # tools/check_sfir.py
        problems = check_sfir.check(json.loads(text)) if hasattr(check_sfir, "check") else []
        if problems:
            raise ValueError("; ".join(map(str, problems))[:400])
        ir = KernelIR.from_json(text)

        stage = "compile"
        kernel = D.compile_kernel(text, target, (), compiler)

        stage = "kernel"
        k = D.read_kernel(kernel)
        res["program_words"] = len(k["program"]["words"]) if isinstance(k.get("program"), dict) else None

        stage = "plan"
        spec = json.loads((folder / "inputs.json").read_text())
        expected = json.loads((folder / "expected.json").read_text())["outputs"]
        buffers, scalars = _inputs(spec)
        stage_box = {"stage": "plan"}
        if no_sim:
            def run(plan):
                want = {n: (v["codes"] if "codes" in v else v["values"]) for n, v in expected.items()}
                path = Path(no_sim) / f"{name}.run.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(D.to_run_file(plan, expected=want), indent=1) + "\n")
                res["run_file"], res["launches"] = str(path), len(plan.launches)
                raise _Planned
        else:
            from sf.kernels._chipsim import SuperfloatSimRunner
            runner = SuperfloatSimRunner()

            def run(plan):
                stage_box["stage"] = "run"
                return runner(plan)

        drv = D.AtreidesDriver(runner=run, target=target, compiler=compiler)
        grid = tuple(spec["grid"]) + (1,) * (3 - len(spec["grid"]))
        try:
            drv.launch(ir, grid, (1, 1, 1), buffers, scalars)
        except _Planned:
            res["planned_only"] = True
            return res
        finally:
            stage = stage_box["stage"]
        res["launches"], res["cycles"] = len(runner.launches), runner.cycles

        stage = "bits"
        wrong, total = 0, 0
        for out, want in expected.items():
            got = buffers[out]
            want = np.array(want["codes"] if "codes" in want else want["values"], dtype=np.int64)
            total += want.size
            wrong += int((got.reshape(-1)[:want.size] != want).sum())
        res["outputs_checked"], res["outputs_wrong"] = total, wrong
        if wrong:
            raise AssertionError(f"{wrong} of {total} output codes differ from expected.json")
        res["passed"] = True
    except Exception as e:                                       # report, keep going with the next kernel
        res["failed_stage"] = stage
        res["error"] = f"{type(e).__name__}: {e}".strip()[:600]
        if os.environ.get("SF_CHECK_TRACEBACK"):
            traceback.print_exc()
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--compiler", help="the compiler command (default: $SF_COMPILER or superfloat-compile)")
    ap.add_argument("--fake", action="store_true", help="self-test with tests/fake_superfloat_compile.py (axpy only)")
    ap.add_argument("--target", default=D.DEFAULT_TARGET)
    ap.add_argument("--examples", default=str(ROOT / "examples" / "sfir"))
    ap.add_argument("--only", help="comma-separated kernel names")
    ap.add_argument("--json", help="write the results here")
    ap.add_argument("--no-sim", metavar="DIR", help="no superfloat.sim here: stop after stage 4 and write run files to DIR")
    a = ap.parse_args(argv)

    if not a.no_sim:
        try:
            import superfloat_sim  # noqa: F401
        except ImportError:
            sys.exit("superfloat.sim is not importable: build it with this Python and put its python/ folder on "
                     "PYTHONPATH, or use --no-sim DIR to stop after stage 4 and write run files")

    folders = sorted(p for p in Path(a.examples).iterdir() if (p / "kernel.sfir.json").exists())
    only = set(a.only.split(",")) if a.only else ({"axpy"} if a.fake else None)
    if only:
        folders = [f for f in folders if f.name in only]
    saved_env, saved_cache = os.environ.get("FAKE_COMPILE_LAUNCH"), D._CACHE_DIR
    if a.fake:
        compiler = FAKE
        os.environ.setdefault("FAKE_COMPILE_LAUNCH", json.dumps({"lanes_per_program": 8, "threads_per_program": 8}))
    else:
        compiler = a.compiler or os.environ.get("SF_COMPILER") or "superfloat-compile"

    print(f"compiler: {compiler}")
    try:
        print(f"version:  {D.compiler_version(D._command(compiler))}")
    except Exception as e:
        print(f"version:  unavailable ({type(e).__name__}: {e})")
    print(f"target:   {a.target}\n")

    try:
        with tempfile.TemporaryDirectory() as cache:
            D._CACHE_DIR = cache                   # never reuse a stale compile while checking
            results = [check_one(f, compiler, a.target, cache, a.no_sim) for f in folders]
    finally:                                       # leave the process as it was (main() is also called from tests)
        D._CACHE_DIR = saved_cache
        if saved_env is None:
            os.environ.pop("FAKE_COMPILE_LAUNCH", None)
        else:
            os.environ["FAKE_COMPILE_LAUNCH"] = saved_env

    w = max([len(r["kernel"]) for r in results] + [6])
    print(f"{'kernel':<{w}}  result   stage     words  launches        cycles  outputs")
    for r in results:
        ok = "PASS" if r["passed"] else ("PLANNED" if r.get("planned_only") else "FAIL")
        stage = "" if r["passed"] or r.get("planned_only") else r["failed_stage"]
        words = r["program_words"] if r["program_words"] is not None else "-"
        launches = r["launches"] if r["launches"] is not None else "-"
        cycles = f"{r['cycles']:,}" if r["cycles"] is not None else "-"
        outs = f"{r['outputs_checked'] - (r['outputs_wrong'] or 0)}/{r['outputs_checked']}" if r["outputs_checked"] else "-"
        print(f"{r['kernel']:<{w}}  {ok:<7}  {stage:<8}  {words!s:>5}  {launches!s:>8}  {cycles:>12}  {outs}")
    for r in results:
        if r.get("planned_only"):
            print(f"\n{r['kernel']}: stages 1 to 4 pass; run it on superfloat.sim with:  "
                  f"python tools/make_chip_run.py --sim {r['run_file']}")
        elif not r["passed"]:
            print(f"\n{r['kernel']} failed at '{r['failed_stage']}': {r['error']}")
    n = sum(r["passed"] for r in results)
    planned = sum(bool(r.get("planned_only")) for r in results)
    print(f"\n{n} of {len(results)} kernels pass all six stages" + (f"; {planned} pass stages 1 to 4 (run files written)" if planned else ""))
    if a.json:
        Path(a.json).write_text(json.dumps({"compiler": compiler, "target": a.target, "results": results}, indent=1) + "\n")
    if a.no_sim:
        return 0 if results and planned == len(results) else 1
    return 0 if results and n == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
