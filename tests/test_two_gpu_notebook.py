"""The notebook for the two-GPU check must be complete and must show every failure.

These tests need no GPU and no network, so they do not run its installation or its checks.
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "kaggle" / "two-gpu-check" / "two-gpu-check.ipynb"


def code_cells():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]


def cell(number):
    """The code cell that starts with the comment `# <number>. `."""
    found = [source for source in code_cells() if source.startswith(f"# {number}. ")]
    assert len(found) == 1, f"{len(found)} cells start with '# {number}. '"
    return found[0]


@pytest.fixture
def setup():
    """The names that cell 0 defines for the other cells."""
    names = {}
    exec(cell(0), names)
    return names


def test_cells_are_in_order_and_compile():
    for number, source in enumerate(code_cells()):
        assert source.startswith(f"# {number}. ")
        compile(source, f"cell {number}", "exec")
    assert number == 8


def test_no_output_is_stored():
    for stored in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if stored["cell_type"] == "code":
            assert stored["outputs"] == [] and stored["execution_count"] is None


def test_every_command_checks_its_exit_code():
    calls = [
        node for source in code_cells() for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and ast.unparse(node.func).startswith("subprocess.")
    ]
    assert calls
    for call in calls:
        assert ast.unparse(call.func) == "subprocess.run"
        assert "check=True" in ast.unparse(call)


def test_runs_every_file_that_starts_ranks():
    named = set(re.findall(r"tests/\w+\.py", cell(7)))
    starts_ranks = {
        f"tests/{path.name}" for path in (ROOT / "tests").glob("test_*.py")
        if "run_ranks(" in path.read_text(encoding="utf-8") and path != Path(__file__)
    }
    # The benchmark trains on the CPU by design
    assert named == starts_ranks - {"tests/test_benchmark_training.py"}
    assert 'EMBEDGUARD_TEST_DEVICE="cuda"' in cell(7)


def test_the_check_for_cuda_is_alone_in_its_cell():
    assert [n for n, source in enumerate(code_cells()) if "torch.cuda" in source] == [4]
    assert len(re.findall(r"\brun\(", cell(4))) == 1


def test_a_failed_command_shows_its_output_and_stops(setup, capsys):
    with pytest.raises(subprocess.CalledProcessError):
        setup["run"]("step", "sh", "-c", "echo out; echo problem >&2; exit 3")
    shown = capsys.readouterr().out
    assert "out" in shown and "problem" in shown
    assert "step" not in setup["results"]


def test_a_command_without_the_expected_line_stops(setup):
    with pytest.raises(RuntimeError, match="nccl"):
        setup["run"]("step", "echo", "Backend gloo, device cpu", expect="Backend nccl")
    assert "step" not in setup["results"]


def test_an_earlier_result_does_not_survive_a_failure(setup):
    setup["run"]("step", "echo", "good")
    assert setup["results"]["step"] == "good"
    with pytest.raises(subprocess.CalledProcessError):
        setup["run"]("step", "false")
    assert "step" not in setup["results"]


@pytest.mark.parametrize("gpus", [None, 0, 1, 2])
def test_two_gpus_are_required(setup, tmp_path, monkeypatch, gpus):
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    if gpus is None:
        monkeypatch.setenv("PATH", str(tmp_path))  # no nvidia-smi
    else:
        fake = tmp_path / "nvidia-smi"
        lines = "".join(f"echo 'GPU {n}: Tesla T4 (UUID: GPU-secret{n})'\n" for n in range(gpus))
        fake.write_text(f"#!/bin/sh\n{lines}")
        fake.chmod(0o755)
    exec_setup = {}
    exec(cell(0), exec_setup)  # again, because it copies PATH
    if gpus == 2:
        exec(cell(1), exec_setup)
        assert exec_setup["results"]["GPUs"] == "Tesla T4, Tesla T4"
    else:
        with pytest.raises(RuntimeError, match="two GPUs"):
            exec(cell(1), exec_setup)


def test_the_sharded_example_must_use_the_gpus(setup, tmp_path):
    torchrun = tmp_path / "env" / "bin" / "torchrun"
    torchrun.parent.mkdir(parents=True)
    setup.update(work=tmp_path, repo=tmp_path)

    torchrun.write_text("#!/bin/sh\necho 'Backend gloo, device cpu'\n")
    torchrun.chmod(0o755)
    with pytest.raises(RuntimeError, match="Sharded example"):
        exec(cell(6), setup)

    torchrun.write_text("#!/bin/sh\necho 'Backend nccl, device cuda'\n")
    exec(cell(6), setup)
    assert setup["results"]["Sharded example"] == "Backend nccl, device cuda"


def test_skipped_tests_are_collected_in_jupyter(tmp_path, monkeypatch):
    monkeypatch.setenv("FORCE_COLOR", "1")  # as Jupyter's kernel does
    (tmp_path / "tests").mkdir()
    for name in re.findall(r"tests/\w+\.py", cell(7)):
        (tmp_path / name).write_text("")
    (tmp_path / "tests" / "test_sync.py").write_text(
        "import pytest\n"
        "def test_passes(): pass\n"
        "def test_skips(): pytest.skip('4 ranks need 4 GPUs, but there are 2')\n"
    )
    names = {"python": sys.executable, "repo": tmp_path}
    exec(cell(0), names)  # here, because it copies FORCE_COLOR
    exec(cell(7), names)
    assert len(names["skipped"]) == 1
    assert names["skipped"][0].endswith("4 ranks need 4 GPUs, but there are 2")
    assert "1 passed, 1 skipped" in names["results"]["Tests"]
    assert "\x1b" not in names["skipped"][0] + names["results"]["Tests"]


def test_the_summary_needs_every_step(setup, capsys):
    steps = ["GPUs", "Commit", "Versions", "CUDA", "README example", "Sharded example", "Tests"]
    for step in steps:
        setup["results"][step] = f"result of {step}"
    setup["skipped"] = ["SKIPPED [1] needs 4 ranks"]
    exec(cell(8), setup)
    shown = capsys.readouterr().out
    assert all(f"{step}: result of {step}" in shown for step in steps)
    assert "SKIPPED [1] needs 4 ranks" in shown

    del setup["results"]["Tests"]
    with pytest.raises(RuntimeError, match="Tests"):
        exec(cell(8), setup)
