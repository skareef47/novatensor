"""One-command hardware validation: real PyTorch on CPU, then CUDA, then the trials.

    python scripts/validate_hardware.py                 # everything
    python scripts/validate_hardware.py --skip-scripts  # tests only (a few minutes)
    python scripts/validate_hardware.py --only env cuda # named steps only

Every step runs in its own fresh Python process, so no step's global settings
(``cudnn.benchmark``), model state or CUDA allocations can reach another; GPU
memory in use is read from ``nvidia-smi`` before and after each step to check that.
Nothing is installed, upgraded or modified: the driver only runs the project's own
tests and scripts and writes logs.

Output goes to ``hw_validation/<UTC timestamp>/`` under the project (override with
``--out``): one log per step, ``junit_*.xml`` for each pytest step, ``cuda_report.jsonl``
(the numbers the CUDA tests measured), and ``summary.json`` / ``summary.md``.
Steps: env, cpu_torch, cpu_scripts, cuda, trial_all, trial_architectures,
trial_full_stack, full_suite.

Exit status is 0 only if every requested step passed. A step that could not run
(for instance every test skipped because there is no CUDA device) is reported as
"skipped", never as a pass, and makes the exit status non-zero.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = ["env", "cpu_torch", "cpu_scripts", "cuda", "trial_all",
         "trial_architectures", "trial_full_stack", "full_suite"]


def gpu_used_mib() -> float | None:
    """GPU memory in use by *everything* on the card, from nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
        return float(out.stdout.strip().splitlines()[0]) if out.returncode == 0 else None
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


class PeakGpu:
    """Samples nvidia-smi while a step runs, to record peak card-wide usage."""

    def __init__(self, interval: float = 0.5) -> None:
        self.interval, self.peak, self._stop = interval, None, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            used = gpu_used_mib()
            if used is not None and (self.peak is None or used > self.peak):
                self.peak = used
            self._stop.wait(self.interval)

    def __enter__(self) -> "PeakGpu":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


def child_env(extra: dict | None = None) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra or {})
    return env


class NoSampling:
    """Stand-in for PeakGpu when polling would disturb the thing being timed."""

    peak = None

    def __enter__(self) -> "NoSampling":
        return self

    def __exit__(self, *exc) -> None:
        return None


def run_step(name: str, argv: list[str], out: Path, *, timeout: int, extra_env=None,
             sample_gpu: bool = True) -> dict:
    log = out / f"{name}.log"
    before = gpu_used_mib()
    start = time.time()
    status, code = "passed", None
    sampler = PeakGpu() if sample_gpu else NoSampling()
    with sampler as peak, open(log, "w", encoding="utf-8", errors="replace") as fh:
        fh.write(f"$ {' '.join(argv)}\n\n")
        fh.flush()
        try:
            proc = subprocess.run(
                argv, cwd=ROOT, env=child_env(extra_env), stdout=fh,
                stderr=subprocess.STDOUT, timeout=timeout,
            )
            code = proc.returncode
            status = "passed" if code == 0 else "failed"
        except subprocess.TimeoutExpired:
            status = "timeout"
    return {
        "step": name, "status": status, "returncode": code,
        "seconds": round(time.time() - start, 1), "log": log.name,
        "gpu_used_mib_before": before, "gpu_used_mib_peak": peak.peak,
        "gpu_used_mib_after": gpu_used_mib(),
    }


def junit_counts(path: Path) -> dict | None:
    if not path.exists():
        return None
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root)
    t = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    t["passed"] = t["tests"] - t["failures"] - t["errors"] - t["skipped"]
    skips = []
    for case in root.iter("testcase"):
        s = case.find("skipped")
        if s is not None:
            skips.append(f"{case.get('classname')}::{case.get('name')} -- {s.get('message', '')}")
    t["skip_reasons"] = skips
    return t


ENV_PROBE = r'''
import json, platform, sys
info = {"python": sys.version, "executable": sys.executable, "platform": platform.platform()}
try:
    import torch
    info["torch"] = torch.__version__
    info["torch_cuda_build"] = torch.version.cuda
    info["cuda_available"] = torch.cuda.is_available()
    info["cudnn_version"] = torch.backends.cudnn.version()
    info["cudnn_enabled"] = torch.backends.cudnn.enabled
    info["cudnn_benchmark_default"] = torch.backends.cudnn.benchmark
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        info.update(gpu=p.name, compute_capability=list(torch.cuda.get_device_capability(0)),
                    total_vram_mib=round(p.total_memory / 2**20), free_vram_mib=round(free / 2**20),
                    bf16_supported=torch.cuda.is_bf16_supported(), device_count=torch.cuda.device_count())
except Exception as exc:
    info["torch_error"] = f"{type(exc).__name__}: {exc}"
for mod in ("numpy", "pytest"):
    try:
        info[mod] = __import__(mod).__version__
    except Exception as exc:
        info[mod] = f"missing ({exc})"
try:
    import novatensor
    info["novatensor_file"] = novatensor.__file__
    info["novatensor_version"] = novatensor.__version__
except Exception as exc:
    info["novatensor_error"] = f"{type(exc).__name__}: {exc}"
print(json.dumps(info, indent=2))
'''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only", nargs="+", choices=STEPS)
    ap.add_argument("--skip-scripts", action="store_true",
                    help="skip the three benchmark scripts (the slow part)")
    ap.add_argument("--sample-scripts", action="store_true",
                    help="poll nvidia-smi during the benchmark scripts. Off by default: on "
                         "Windows each poll can stall the GPU and distort the timings the "
                         "scripts exist to measure (the scripts report their own peak VRAM)")
    ap.add_argument("--script-timeout", type=int, default=3600, help="seconds per script")
    args = ap.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or ROOT / "hw_validation" / stamp
    out.mkdir(parents=True, exist_ok=True)
    wanted = args.only or [s for s in STEPS
                           if not (args.skip_scripts and s.startswith("trial_"))]
    py = sys.executable
    pytest = [py, "-m", "pytest", "-p", "no:cacheprovider", "-v", "-rs", "--tb=short"]
    report = out / "cuda_report.jsonl"
    (out / "env_probe.py").write_text(ENV_PROBE, encoding="utf-8")
    results: dict[str, dict] = {}
    print(f"validation output: {out}\nsteps: {', '.join(wanted)}\n", flush=True)

    plan = {
        "env": ([py, str(out / "env_probe.py")], 300, None, None),
        "cpu_torch": (pytest + ["tests/test_equivalence_torch.py", f"--junitxml={out / 'junit_cpu_torch.xml'}"],
                      1800, None, "junit_cpu_torch.xml"),
        "cpu_scripts": (pytest + ["tests/test_trial_scripts.py", f"--junitxml={out / 'junit_cpu_scripts.xml'}"],
                        1800, None, "junit_cpu_scripts.xml"),
        "cuda": (pytest + ["tests/test_cuda_hardware.py", f"--junitxml={out / 'junit_cuda.xml'}"],
                 3600, {"NT_HW_REPORT": str(report)}, "junit_cuda.xml"),
        "trial_all": ([py, "-u", "scripts/trial_all.py"], args.script_timeout, None, None),
        "trial_architectures": ([py, "-u", "scripts/trial_architectures.py"], args.script_timeout, None, None),
        "trial_full_stack": ([py, "-u", "scripts/trial_full_stack.py"], args.script_timeout, None, None),
        "full_suite": (pytest + [f"--junitxml={out / 'junit_full.xml'}"], 3600, None, "junit_full.xml"),
    }
    for name in STEPS:
        if name not in wanted:
            continue
        argv, timeout, extra, junit = plan[name]
        print(f"[{name}] running ...", flush=True)
        res = run_step(name, argv, out, timeout=timeout, extra_env=extra,
                       sample_gpu=args.sample_scripts or not name.startswith("trial_"))
        if junit:
            res["junit"] = junit_counts(out / junit)
            c = res["junit"]
            if c and c["passed"] == 0 and c["failures"] + c["errors"] == 0 and c["skipped"]:
                # collected but nothing ran (no torch, no CUDA): not a pass, not a failure
                res["status"] = "skipped"
        results[name] = res
        counts = res.get("junit")
        extra_txt = (f"  passed={counts['passed']} failed={counts['failures'] + counts['errors']} "
                     f"skipped={counts['skipped']}") if counts else ""
        print(f"[{name}] {res['status']} in {res['seconds']}s{extra_txt}", flush=True)
        if name == "env":
            try:
                results[name]["info"] = json.loads(
                    (out / "env.log").read_text(encoding="utf-8").split("\n\n", 1)[1])
            except (ValueError, IndexError, OSError):
                pass

    summary = {"started": stamp, "host": platform.node(), "root": str(ROOT), "results": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [f"# NovaTensor hardware validation {stamp}", "",
             "| step | status | seconds | passed | failed | skipped | GPU MiB before/peak/after |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in results.items():
        c = r.get("junit") or {}
        lines.append(f"| {name} | {r['status']} | {r['seconds']} | {c.get('passed', '-')} | "
                     f"{(c.get('failures', 0) + c.get('errors', 0)) if c else '-'} | {c.get('skipped', '-')} | "
                     f"{r['gpu_used_mib_before']}/{r['gpu_used_mib_peak']}/{r['gpu_used_mib_after']} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nLogs: {out}")
    bad = [n for n, r in results.items() if r["status"] != "passed"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
