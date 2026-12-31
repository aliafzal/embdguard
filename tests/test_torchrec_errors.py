"""Without a working TorchRec, the package imports and says clearly what is missing."""
import os
import subprocess
import sys

import pytest

NO_DRIVER = "libnvidia-ml.so.1: cannot open shared object file: No such file or directory"
MISMATCH = "undefined symbol: _ZN3c1021throwNullDataPtrErrorEv"

IMPORT_EXAMPLES = "import embedguard.examples"
CREATE_GUARD = "import torch, embedguard; embedguard.EmbedGuard(torch.nn.Linear(2, 2))"


def run_with_broken_torchrec(tmp_path, torchrec_source, code):
    """Run code in a new process where `import torchrec` runs torchrec_source."""
    package = tmp_path / "torchrec"
    package.mkdir()
    (package / "__init__.py").write_text(torchrec_source)
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    return subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=300,
    )


def library_error(reason):
    """How fbgemm-gpu fails: a general OSError, with the real reason as its cause."""
    return f"raise OSError('Could not load this library: fbgemm_gpu_py.so') from OSError({reason!r})"


MISSING = "raise ModuleNotFoundError(\"No module named 'torchrec'\")"


def test_package_imports_without_torchrec(tmp_path):
    code = "import embedguard, embedguard.detectors, embedguard.evaluation.compare"
    result = run_with_broken_torchrec(tmp_path, MISSING, code)
    assert result.returncode == 0, result.stderr


def test_examples_without_torchrec_name_the_platform(tmp_path):
    result = run_with_broken_torchrec(tmp_path, MISSING, IMPORT_EXAMPLES)
    assert result.returncode != 0
    assert "\nImportError: TorchRec requires Linux on x86_64" in result.stderr


@pytest.mark.parametrize("code", [IMPORT_EXAMPLES, CREATE_GUARD])
@pytest.mark.parametrize("reason, advice", [
    (NO_DRIVER, ["NVIDIA driver", "https://download.pytorch.org/whl/cpu"]),
    (MISMATCH, ["do not match", "torch 2.14", "fbgemm-gpu 1.9", "torchrec 1.9"]),
])
def test_library_that_does_not_load_is_explained(tmp_path, code, reason, advice):
    result = run_with_broken_torchrec(tmp_path, library_error(reason), code)
    assert result.returncode != 0
    message = result.stderr.rsplit("\nImportError: ", 1)
    assert len(message) == 2, result.stderr
    for text in advice:
        assert text in message[1]
    assert reason in result.stderr  # the original error stays visible as the cause
