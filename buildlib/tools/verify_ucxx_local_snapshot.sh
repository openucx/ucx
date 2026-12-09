#!/bin/bash
#
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See file LICENSE for terms.

set -euo pipefail

seed_artifact=${1:?seed artifact required}
work_dir=$(mktemp -d /tmp/ucxx-snapshot-check.XXXXXX)
export UCXX_CONDA_SNAPSHOT_DIR="$work_dir/channels"
export CONDA_PKGS_DIRS="$work_dir/conda-pkgs"
export UCX_PR_TARBALL="$work_dir/ucx-pr.tar.gz"

# Resolve the UCX toolchain used by build_ucxx.sh.
conda create --dry-run --json -y --override-channels -c conda-forge \
  -p "$work_dir/toolchain-plan" \
  gcc=14 gxx=14 binutils make autoconf automake libtool=2.4.7 sysroot_linux-aarch64=2.17 \
  cuda-cudart-dev cuda-driver-dev cuda-nvml-dev cuda-crt cuda-cccl \
  "cuda-version=${RAPIDS_CUDA_VERSION%.*}" > "$work_dir/toolchain.json"

# The Python package test selected these additional archives in build 149718.
conda create --dry-run --json -y --no-deps --override-channels -c conda-forge \
  -p "$work_dir/test-plan" \
  cpython=3.15.2=py315hd8ed1ab_103 cuda-bindings=12.9.11=py315h21cb6cd_0 \
  cuda-core=1.3.1=cuda12_py315h16c90f3_0 numpy=2.5.5=py315hd081b43_1 \
  python-gil=3.15.2=h4df99d1_103 > "$work_dir/tests.json"

# Extract only the dependency manifests from the earlier packages.
/opt/conda/bin/python - "$seed_artifact" "$work_dir" <<'PY'
import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from conda_package_handling.api import extract
from ruamel.yaml import YAML

seed_dir, work_dir = map(Path, sys.argv[1:])
artifacts = sorted(seed_dir.rglob("*.conda"))
if not artifacts:
    raise SystemExit(f"No seed package manifests in {seed_dir}")

records = {}
yaml = YAML(typ="safe")
for artifact in artifacts:
    with TemporaryDirectory(dir=work_dir) as metadata:
        extract(str(artifact), dest_dir=metadata, components=["info"])
        recipe = yaml.load(Path(metadata, "info/recipe/rendered_recipe.yaml"))
    for section in ("finalized_dependencies", "finalized_cache_dependencies"):
        environments = recipe.get(section) or {}
        for environment in ("build", "host"):
            for record in (environments.get(environment) or {}).get("resolved", []):
                if not record["url"].startswith("file:"):
                    records[record["url"]] = record

for name in ("toolchain.json", "tests.json"):
    for record in json.loads((work_dir / name).read_text())["actions"]["FETCH"]:
        records[record["url"]] = record

indexes = {}
for channel in ("conda-forge", "rapidsai-nightly"):
    for subdir in ("linux-aarch64", "noarch"):
        path = work_dir / "channels" / channel / subdir
        path.mkdir(parents=True)
        indexes[path] = {
            "info": {"subdir": subdir},
            "packages": {},
            "packages.conda": {},
            "repodata_version": 1,
        }

downloads = []
for url, record in records.items():
    match = re.fullmatch(
        r"https://conda\.anaconda\.org/(conda-forge|rapidsai-nightly)"
        r"/(linux-aarch64|noarch)/([\w.+-]+\.(?:conda|tar\.bz2))",
        url,
    )
    if not match:
        raise SystemExit(f"Unexpected archive URL in manifest: {url}")
    channel, subdir, filename = match.groups()
    destination = work_dir / "channels" / channel / subdir / filename
    downloads.append((url, destination, record["sha256"]))
    archive_type = "packages.conda" if filename.endswith(".conda") else "packages"
    indexes[destination.parent][archive_type][filename] = {
        key: value for key, value in record.items()
        if key not in ("url", "fn", "channel", "base_url")
    }

def download(package):
    url, destination, expected = package
    subprocess.run(
        ["curl", "-fsSL", "--retry", "5", "--connect-timeout", "15",
         "--max-time", "300", "-o", str(destination), url],
        check=True,
    )
    with destination.open("rb") as archive:
        if hashlib.file_digest(archive, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {url}")

print(f"Staging {len(downloads)} dependency archives under {work_dir}", flush=True)
with ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(download, downloads))
for directory, index in indexes.items():
    (directory / "repodata.json").write_text(json.dumps(index))
PY

build_wrapper="$(dirname "$0")/build_ucxx.sh"
bash "$build_wrapper" ucx_pr
conda list --name ucx-build --explicit > "$work_dir/installed-ucx.txt"
awk -v local_url="file://$UCXX_CONDA_SNAPSHOT_DIR/conda-forge/" '
  /^[[:alpha:]]+:\/\// {
    if (index($0, local_url) != 1) exit 1
    found = 1
  }
  END { if (!found) exit 1 }
' "$work_dir/installed-ucx.txt"
printf 'UCX toolchain installed from %s\n' "$UCXX_CONDA_SNAPSHOT_DIR/conda-forge"
bash "$build_wrapper" conda_cpp
bash "$build_wrapper" conda_python

for name in libucxx ucxx; do
  packages=("$RAPIDS_BLD_OUTPUT_DIR"/linux-aarch64/"$name"-[0-9]*.conda)
  test -s "${packages[0]}"
  printf 'Built from the temporary local channel: %s\n' "${packages[@]}"
done
