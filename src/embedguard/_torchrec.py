"""Clear errors for a TorchRec that is missing or does not load."""


def torchrec_import_error(error: Exception) -> ImportError:
    """Turn a failed TorchRec import into an ImportError that says what to do.

    TorchRec loads fbgemm-gpu's compiled library. When that fails, PyTorch raises
    an OSError, and the reason is only in the OSError's cause.
    """
    if not isinstance(error, OSError):
        return ImportError(
            f"TorchRec requires Linux on x86_64, and could not be imported here: {error}"
        )
    reasons = []
    cause = error
    while cause is not None:
        reasons.append(str(cause))
        cause = cause.__cause__
    if any("libnvidia-ml.so.1" in reason for reason in reasons):
        return ImportError(
            "TorchRec could not load libnvidia-ml.so.1, which comes with the NVIDIA driver. "
            "Install the NVIDIA driver, or on a machine without a GPU install the CPU builds of "
            "torch, fbgemm-gpu and torchrec from https://download.pytorch.org/whl/cpu"
        )
    return ImportError(
        "TorchRec's compiled library did not load. The installed torch and fbgemm-gpu versions "
        "probably do not match. Supported together: torch 2.14, fbgemm-gpu 1.9 and torchrec 1.9."
    )
