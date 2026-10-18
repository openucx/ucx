# Azure wrapper around rapidsai/ci-wheel: chmod /pyenv so the non-root UID Azure runs
# steps as can write there (rapidsai owns it as root); + adds gdb for stack capture;
# + drops the RAPIDS nightly pip index.
# One image per CUDA major: the default BASE_IMAGE is the cuda13 base, the cuda12
# image overrides it with rapidsai/ci-wheel:26.12-cuda12.9.2-rockylinux8-py3.12.
#
# Build + push both arches (from the repo root; <REV> is new for every rebuild):
#   docker buildx build --platform linux/amd64,linux/arm64 --push \
#       -t harbor.mellanox.com/ucx/rapidsai-ci-wheel:26.12-cuda13-azp-<REV> \
#       -f buildlib/dockers/rapidsai-ci-wheel.Dockerfile buildlib/dockers
#   docker buildx build --platform linux/amd64,linux/arm64 --push \
#       --build-arg BASE_IMAGE=rapidsai/ci-wheel:26.12-cuda12.9.2-rockylinux8-py3.12 \
#       -t harbor.mellanox.com/ucx/rapidsai-ci-wheel:26.12-cuda12-azp-<REV> \
#       -f buildlib/dockers/rapidsai-ci-wheel.Dockerfile buildlib/dockers
# CI pulls these tags through the rdmz-harbor.rdmz.labs.mlnx mirror; keep the
# image refs in buildlib/pr/main.yml in sync with the pushed tags.

ARG BASE_IMAGE=rapidsai/ci-wheel:26.12-cuda13.4.3-rockylinux8-py3.12
FROM ${BASE_IMAGE}

# enroot copies labels into /etc/rc as comments; the base's multi-line description breaks it on Slurm.
LABEL org.opencontainers.image.description="UCX CI wrapper of a RAPIDS CI image"

RUN chmod -R o+rwX /pyenv \
 && dnf --refresh --disablerepo=powertools install -y gdb \
 && dnf clean all \
 && pip config --global unset global.extra-index-url
