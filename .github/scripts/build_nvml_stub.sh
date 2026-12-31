#!/bin/sh
# Build a stand-in for libnvidia-ml.so.1, which comes with the NVIDIA driver.
# PyPI's fbgemm-gpu does not load without it, and GitHub's standard machines have no GPU.
# Every function returns 12 (library not found), so this only lets the package be
# imported. It does not show that anything works on a GPU.
#
# Usage: build_nvml_stub.sh OUTPUT_FOLDER, with fbgemm-gpu and torch installed.
set -eu
out=$1
mkdir -p "$out"
site=$(python -c 'import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec("torch").origin)))')
nm -D --undefined-only "$site"/fbgemm_gpu/*.so "$site"/torch/lib/*.so \
  | grep -o 'nvml[A-Za-z0-9_]*' | sort -u \
  | sed 's/.*/int &(void) { return 12; }/' > "$out/nvml.c"
test -s "$out/nvml.c"
gcc -shared -fPIC -Wl,-soname,libnvidia-ml.so.1 -o "$out/libnvidia-ml.so.1" "$out/nvml.c"
