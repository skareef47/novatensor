"""The hardware validation scripts must judge candidates against the original.

`scripts/trial_all.py`, `trial_architectures.py` and `trial_full_stack.py` used to
apply each candidate's `cudnn.benchmark` and channels_last and only then call
`check_equivalence`, so a candidate that changed only those was compared with
itself and reported "identical" (B5, in the validation scripts rather than in
`tune()`). The correct logic now lives once, in `novatensor.adapters.configs`
(`capture_original`, `compare_candidate`), and `tune()` and all three scripts call it.

Two kinds of test here, and what each can and cannot show:

* **Behaviour of the shared helpers** runs the real helpers, `preserved` and
  gradient comparison against the numpy stand-in for torch from
  `torch_stub.py`. It shows the helper compares layout- and
  benchmark-only candidates with the original, is order independent and restores
  state. It cannot show anything about a GPU.
* **Structure of tune() and the three scripts** parses their source. It shows each
  uses the package helpers, captures the reference before applying anything, and runs
  every comparison inside a `preserved` block. It does not run the scripts: they
  need CUDA, a real model and minutes of timing. Whether a script's printed
  numbers are right is a hardware question this file cannot answer.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ROOT / "scripts"

from torch_stub import (  # shared numpy stand-in for torch; see conftest.py
    ALL,
    BENCHMARK,
    BOTH,
    CHANNELS_LAST,
    FP16_ONLY,
    World,
    assert_ambient_equal,
    references,
    run_tune,
)

from novatensor.adapters import configs as cfg_mod
from novatensor.adapters.configs import TrainingConfig
from novatensor.adapters.timing import preserved

SCRIPT_NAMES = ["trial_all.py", "trial_architectures.py", "trial_full_stack.py"]
BATCHES = [(1.0, 0), (2.0, 0), (3.0, 0)]
DEVICE = SimpleNamespace(type="cpu")


def _helper():
    """The shared implementation: the package's own, which tune() and the scripts call."""
    return cfg_mod


@contextlib.contextmanager
def scripts_world(hook=None):
    world = World(hook)
    with mock.patch.dict(sys.modules, {"torch": world.torch}), mock.patch.object(
        cfg_mod, "make_step", side_effect=world.make_step
    ):
        yield world


def evaluate(world, configs, *, catch=False):
    """What the scripts do: capture once, then compare each candidate in `preserved`."""
    helper = _helper()
    model, opt = world.model, world.optimizer
    reference = helper.capture_original(model, opt, None, DEVICE, BATCHES)
    out = {}
    for config in configs:
        try:
            with preserved(model, opt):
                eq = helper.compare_candidate(model, opt, None, DEVICE, config, reference)
        except Exception:
            if not catch:
                raise
            continue
        out[config.name] = (eq.direction_deviation, eq.norm_ratio, eq.batches_compared)
    return out


# --- behaviour of the shared helper ------------------------------------------

def test_channels_last_only_candidate_is_compared_with_the_original_not_itself():
    with scripts_world() as w:
        result = evaluate(w, [CHANNELS_LAST])

    assert result[CHANNELS_LAST.name][0] > 1e-8
    assert result[CHANNELS_LAST.name][2] == 3


def test_cudnn_benchmark_only_candidate_is_compared_with_the_original_not_itself():
    with scripts_world() as w:
        result = evaluate(w, [BENCHMARK])

    assert result[BENCHMARK.name][0] > 1e-8
    assert result[BENCHMARK.name][2] == 3


def test_the_reference_is_captured_once_and_under_the_original_state():
    with scripts_world() as w:
        evaluate(w, [CHANNELS_LAST, BENCHMARK, BOTH])

    refs = references(w)
    assert len(refs) == 3                        # one pass, however many candidates
    assert all(e["layout"] == "contiguous_format" and e["benchmark"] is False
               for e in refs)
    kinds = ["ref" if (e["plain"] and e["backward_only"]) else "cand"
             for e in w.events]
    assert kinds[:3] == ["ref"] * 3              # before any candidate ran


ORDERS = [
    [CHANNELS_LAST, BENCHMARK, BOTH],
    [BOTH, BENCHMARK, CHANNELS_LAST],
    [BENCHMARK, BOTH, CHANNELS_LAST],
]


def test_results_do_not_depend_on_the_order_candidates_are_evaluated():
    results = []
    for order in ORDERS:
        with scripts_world() as w:
            results.append(evaluate(w, order))

    assert all(r == results[0] for r in results)


def test_state_is_restored_even_when_a_candidate_raises():
    def explode_for_channels_last(config, backward_only):
        if config.channels_last and backward_only:
            raise RuntimeError("unsupported operation")

    with scripts_world(hook=explode_for_channels_last) as w:
        before = w.ambient()
        with pytest.raises(RuntimeError, match="unsupported operation"):
            evaluate(w, [BENCHMARK, CHANNELS_LAST])

        assert_ambient_equal(before, w.ambient())


def test_a_failing_candidate_does_not_change_what_the_others_measure():
    def explode_for_channels_last(config, backward_only):
        if config.channels_last and not config.cudnn_benchmark and backward_only:
            raise RuntimeError("unsupported operation")

    with scripts_world(hook=explode_for_channels_last) as w:
        mixed = evaluate(w, [BENCHMARK, CHANNELS_LAST, BOTH], catch=True)
    with scripts_world() as w:
        clean = evaluate(w, [BENCHMARK, BOTH])

    assert CHANNELS_LAST.name not in mixed
    assert mixed == clean


def test_configuring_first_and_then_calling_check_equivalence_cannot_see_these_candidates():
    """Why the scripts can't keep doing what they did.

    This passes before and after the fix: it documents a limit of
    `check_equivalence`, which runs both steps in whatever state the caller set
    up. The old scripts set up the candidate's state first.
    """
    from novatensor.adapters import layout
    from novatensor.adapters.equivalence import check_equivalence

    with scripts_world() as w:
        with preserved(w.model, w.optimizer):
            cfg_mod.apply_globals(CHANNELS_LAST)
            layout.apply_to_model(w.model)
            eq = check_equivalence(
                w.model, w.optimizer, BATCHES,
                reference_step=cfg_mod.make_step(
                    w.model, w.optimizer, None, DEVICE, TrainingConfig(),
                    backward_only=True),
                candidate_step=cfg_mod.make_step(
                    w.model, w.optimizer, None, DEVICE, CHANNELS_LAST,
                    backward_only=True),
            )

    assert eq.direction_deviation < 1e-12        # "identical": it compared itself


def test_helper_with_real_torch_compares_channels_last_with_the_original_layout():
    torch = pytest.importorskip("torch")
    nn = torch.nn

    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.Flatten(), nn.Linear(4 * 6 * 6, 2))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.MSELoss()
    device = torch.device("cpu")
    batches = [(torch.randn(2, 3, 8, 8), torch.randn(2, 2)) for _ in range(3)]
    before = [p.detach().clone() for p in model.parameters()]
    helper = _helper()

    reference = helper.capture_original(model, opt, loss_fn, device, batches)
    with preserved(model, opt):
        eq = helper.compare_candidate(
            model, opt, loss_fn, device, TrainingConfig(channels_last=True), reference
        )

    assert eq.batches_compared == 3 and not eq.produced_non_finite
    assert eq.direction_deviation < 1e-4
    assert not model[0].weight.is_contiguous(memory_format=torch.channels_last)
    for was, now in zip(before, model.parameters()):
        assert torch.equal(was, now.detach())


# --- structure of the three scripts ------------------------------------------

def _tree(name):
    path = SCRIPTS / name
    source = path.read_text(encoding="utf-8")
    return source, ast.parse(source, filename=str(path))


def _calls(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if (isinstance(f, ast.Name) and f.id == name) or (
                isinstance(f, ast.Attribute) and f.attr == name
            ):
                yield node


def _inside_preserved(tree, call):
    for node in ast.walk(tree):
        if isinstance(node, ast.With) and any(
            isinstance(i.context_expr, ast.Call)
            and isinstance(i.context_expr.func, ast.Name)
            and i.context_expr.func.id == "preserved"
            for i in node.items
        ):
            if node.lineno <= call.lineno <= node.end_lineno:
                return True
    return False


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_script_is_valid_python(name):
    source, _ = _tree(name)
    compile(source, name, "exec")


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_script_no_longer_calls_check_equivalence_after_configuring_a_candidate(name):
    _, tree = _tree(name)

    assert list(_calls(tree, "check_equivalence")) == []


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_script_uses_the_shared_reference_helper(name):
    _, tree = _tree(name)

    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                and n.module == "novatensor.adapters.configs" for a in n.names}
    assert {"capture_original", "compare_candidate"} <= imported


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_script_captures_the_reference_before_applying_any_candidate_setting(name):
    _, tree = _tree(name)

    captures = [c.lineno for c in _calls(tree, "capture_original")]
    applies = [c.lineno for c in _calls(tree, "apply_globals")]
    compares = [c.lineno for c in _calls(tree, "compare_candidate")]
    assert captures and applies and compares
    assert min(captures) < min(applies)
    assert min(captures) < min(compares)


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_script_runs_every_comparison_inside_a_preserved_block(name):
    _, tree = _tree(name)

    compares = list(_calls(tree, "compare_candidate"))
    assert compares
    assert all(_inside_preserved(tree, c) for c in compares)


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_script_applies_candidate_settings_only_after_its_comparison(name):
    """Within a candidate's block the comparison comes first, so nothing the
    timing setup applies can reach it (the comparison restores regardless)."""
    _, tree = _tree(name)

    for node in ast.walk(tree):
        if isinstance(node, ast.With) and any(
            isinstance(i.context_expr, ast.Call)
            and getattr(i.context_expr.func, "id", "") == "preserved"
            for i in node.items
        ):
            inner = ast.Module(body=node.body, type_ignores=[])
            cmp_lines = [c.lineno for c in _calls(inner, "compare_candidate")]
            app_lines = [c.lineno for c in _calls(inner, "apply_globals")]
            if cmp_lines and app_lines:
                assert min(cmp_lines) < min(app_lines)


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_script_only_offers_cudnn_benchmark_when_it_does_not_overwrite_the_users_setting(name):
    """Offering a benchmark candidate is only meaningful when the user has the flag
    off. A script either says so to `enumerate_configs` or never runs those
    candidates; one that did neither would compare an original that has the flag
    on against a candidate that has it forced off."""
    source, tree = _tree(name)
    for call in _calls(tree, "enumerate_configs"):
        passes_flag = any(k.arg == "include_cudnn_benchmark" for k in call.keywords)
        skips_them = "if config.cudnn_benchmark:" in source
        assert passes_flag or skips_them, f"{name}:{call.lineno}"


def test_tune_tells_enumerate_configs_whether_the_user_already_has_benchmark_on():
    tree = ast.parse((ROOT / "src" / "novatensor" / "tune.py").read_text(encoding="utf-8"))
    (call,) = _calls(tree, "enumerate_configs")
    assert any(k.arg == "include_cudnn_benchmark" for k in call.keywords)


# --- one implementation, shared by tune() and the scripts --------------------

def test_the_scripts_helper_file_has_been_removed_and_nothing_still_imports_it():
    assert not (SCRIPTS / "_reference.py").exists()
    for path in SCRIPTS.glob("*.py"):
        assert "_reference" not in path.read_text(encoding="utf-8"), path.name


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_each_script_imports_the_very_objects_the_package_exports(name):
    _, tree = _tree(name)

    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "novatensor.adapters.configs":
            for alias in node.names:
                if alias.name in ("capture_original", "compare_candidate"):
                    module = importlib.import_module(node.module)
                    assert getattr(module, alias.name) is getattr(cfg_mod, alias.name)
                    found.add(alias.name)
    assert found == {"capture_original", "compare_candidate"}


def test_tune_calls_the_shared_helpers_and_not_the_lower_level_functions_directly():
    tune_tree = ast.parse((ROOT / "src" / "novatensor" / "tune.py").read_text(encoding="utf-8"))

    assert list(_calls(tune_tree, "capture_reference")) == []
    assert list(_calls(tune_tree, "compare_to_reference")) == []
    assert list(_calls(tune_tree, "check_equivalence")) == []
    referenced = {n.attr for n in ast.walk(tune_tree) if isinstance(n, ast.Attribute)}
    assert {"capture_original", "compare_candidate"} <= referenced


def test_tune_runs_the_shared_implementation_once_and_every_candidate_meets_the_same_reference():
    real_capture, real_compare = cfg_mod.capture_original, cfg_mod.compare_candidate
    captured, compared_against = [], []

    def capture(*a, **k):
        ref = real_capture(*a, **k)
        captured.append(ref)
        return ref

    def compare(*a, **k):
        compared_against.append(a[-1])
        return real_compare(*a, **k)

    with mock.patch.object(cfg_mod, "capture_original", side_effect=capture), \
            mock.patch.object(cfg_mod, "compare_candidate", side_effect=compare):
        result, _, _ = run_tune(ALL)

    assert len(captured) == 1
    assert len(compared_against) == len(ALL)
    assert all(ref is captured[0] for ref in compared_against)
    assert len(result.trials) == len(ALL)


# --- the shared helpers themselves --------------------------------------------

def test_capture_original_warms_up_under_the_original_and_captures_the_warmed_state():
    helper = _helper()
    with scripts_world() as w:
        before = w.ambient()
        with preserved(w.model, w.optimizer):
            ref = helper.capture_original(
                w.model, w.optimizer, None, DEVICE, BATCHES,
                warmup_steps=4, warmup_batches=BATCHES,
            )

        # four full steps, then one backward-only pass per batch -- all original state
        plain = [e for e in w.events if e["plain"]]
        assert [e["backward_only"] for e in plain] == [False] * 4 + [True] * 3
        assert all(e["layout"] == "contiguous_format" and e["benchmark"] is False
                   for e in plain)
        # the reference starts from the warmed weights...
        assert ref.snapshot.optimizer_state["steps"] == 4
        # ...and the caller's `preserved` returned the model to what it was.
        assert_ambient_equal(before, w.ambient())


def test_capture_original_without_warmup_leaves_the_model_as_found():
    helper = _helper()
    with scripts_world() as w:
        before = w.ambient()

        helper.capture_original(w.model, w.optimizer, None, DEVICE, BATCHES)

        assert_ambient_equal(before, w.ambient())


def test_a_failing_original_step_propagates_and_restores_state():
    def explode_for_the_original(config, backward_only):
        if config.is_baseline and backward_only:
            raise RuntimeError("original step failed")

    helper = _helper()
    with scripts_world(hook=explode_for_the_original) as w:
        before = w.ambient()
        with pytest.raises(RuntimeError, match="original step failed"):
            helper.capture_original(w.model, w.optimizer, None, DEVICE, BATCHES)

        assert_ambient_equal(before, w.ambient())


def test_a_nan_original_is_reported_as_unverifiable_not_as_identical():
    nan_original = lambda config, bo: "nan" if (config.is_baseline and bo) else None  # noqa: E731
    helper = _helper()
    with scripts_world(hook=nan_original) as w:
        reference = helper.capture_original(w.model, w.optimizer, None, DEVICE, BATCHES)
        eq = helper.compare_candidate(
            w.model, w.optimizer, None, DEVICE, CHANNELS_LAST, reference
        )

    assert reference.non_finite
    assert eq.reference_non_finite and eq.batches_compared == 0


def test_compare_candidate_agrees_with_the_underlying_comparison():
    """The helper adds configuration, not arithmetic."""
    from novatensor.adapters.equivalence import compare_to_reference

    helper = _helper()
    with scripts_world() as w:
        reference = helper.capture_original(w.model, w.optimizer, None, DEVICE, BATCHES)
        via_helper = helper.compare_candidate(
            w.model, w.optimizer, None, DEVICE, BOTH, reference
        )

        def configure():
            cfg_mod.apply_globals(BOTH)
            w.model.to(memory_format="channels_last")

        direct = compare_to_reference(
            w.model, w.optimizer, reference,
            cfg_mod.make_step(w.model, w.optimizer, None, DEVICE, BOTH,
                              backward_only=True, manual_scale=BOTH.equiv_scale),
            configure=configure, grad_scale=BOTH.equiv_scale,
            deviation_floor=BOTH.deviation_floor,
        )

    assert via_helper == direct


def test_an_unchanged_candidate_is_identical_and_fp16_scale_is_divided_back_out():
    with scripts_world() as w:
        result = evaluate(w, [TrainingConfig(), FP16_ONLY])

    assert result[TrainingConfig().name][0] < 1e-12
    assert result[FP16_ONLY.name][1] == pytest.approx(1.0, abs=1e-2)


# --- architecture: no cycles, no API breakage --------------------------------

@pytest.mark.parametrize("modules", [
    "novatensor.adapters.equivalence, novatensor.adapters.configs",
    "novatensor.adapters.configs, novatensor.adapters.equivalence",
    "novatensor.adapters.configs",
    "novatensor.tune",
], ids=["equivalence-first", "configs-first", "configs-alone", "tune"])
def test_modules_import_in_any_order_in_a_fresh_interpreter(modules):
    """A cycle only shows on a cold import, so each order gets its own process."""
    import os
    import subprocess

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src")] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = "import importlib; [importlib.import_module(m.strip()) for m in %r.split(',')]" % modules
    done = subprocess.run([sys.executable, "-c", code], env=env,
                          capture_output=True, text=True)

    assert done.returncode == 0, done.stderr


def test_existing_public_signatures_are_unchanged():
    import inspect

    from novatensor.adapters.equivalence import check_equivalence

    assert list(inspect.signature(check_equivalence).parameters) == [
        "model", "optimizer", "batches", "reference_step", "candidate_step",
        "grad_scale", "deviation_floor",
    ]
    tune_module = importlib.import_module("novatensor.tune")
    assert list(inspect.signature(tune_module.tune).parameters) == [
        "model", "optimizer", "loss_fn", "data", "risk", "planned_steps",
        "warmup_steps", "measure_steps", "timing_warmup", "equivalence_batches",
        "n_batches", "tune_loader", "verbose",
    ]
