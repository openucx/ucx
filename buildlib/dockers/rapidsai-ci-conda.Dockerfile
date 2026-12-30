# Azure wrapper around rapidsai/ci-conda: chmod /opt/conda so the non-root UID Azure runs
# steps as can use conda/python (rapidsai owns it as root); + adds gdb for stack capture;
# + serves the RAPIDS conda channels from the image.
#
# Build + push both arches (from the repo root; <REV> is new for every rebuild):
#   docker buildx build --platform linux/amd64,linux/arm64 --push \
#       -t harbor.mellanox.com/ucx/rapidsai-ci-conda:26.12-azp-<REV> \
#       -f buildlib/dockers/rapidsai-ci-conda.Dockerfile buildlib/dockers
# The CUDA 12 GPU test image is amd64 only, on the CUDA 12.2 base:
#   docker build --build-arg BASE_IMAGE=rapidsai/ci-conda:26.12-cuda12.2.2-ubuntu22.04-py3.12 \
#       -t harbor.mellanox.com/ucx/rapidsai-ci-conda:26.12-cuda12-azp-<REV> \
#       -f buildlib/dockers/rapidsai-ci-conda.Dockerfile buildlib/dockers
# CI pulls this tag through the rdmz-harbor.rdmz.labs.mlnx mirror; keep the
# image refs in buildlib/pr/main.yml in sync with the pushed tags.

ARG BASE_IMAGE=rapidsai/ci-conda:26.12-latest
FROM ${BASE_IMAGE}

# The RAPIDS channels are served from the image, see rapidsai-images.md.
ARG RAPIDS_CHANNEL_URL=https://conda.anaconda.org/rapidsai/noarch
ENV UCXX_RAPIDS_CHANNEL=file:///opt/rapids-channels/rapidsai-nightly
RUN mkdir -p /opt/rapids-channels/rapidsai-nightly/noarch \
 && cd /opt/rapids-channels/rapidsai-nightly/noarch \
 && curl -fsSL --retry 5 \
      -O ${RAPIDS_CHANNEL_URL}/rapids-build-backend-0.4.1-py_0.conda \
      -O ${RAPIDS_CHANNEL_URL}/rapids-dependency-file-generator-1.23.1-pyh4616a5c_0.conda \
 && printf '%s  %s\n' \
      a7e5aefc10ae2817668da60661b0d152f488cf325eaaafd18807ecc64be88fa2 \
      rapids-build-backend-0.4.1-py_0.conda \
      50e0372ac4e649cd3e8372693ba76db32b069966119fb2ad0bb4f5bf3c004d06 \
      rapids-dependency-file-generator-1.23.1-pyh4616a5c_0.conda \
    | sha256sum -c - \
 && python -m conda_index /opt/rapids-channels/rapidsai-nightly \
 && ln -s rapidsai-nightly /opt/rapids-channels/rapidsai \
 && conda config --system --set custom_channels.rapidsai-nightly file:///opt/rapids-channels \
 && conda config --system --set custom_channels.rapidsai file:///opt/rapids-channels \
 && pip config --global unset global.extra-index-url

RUN chmod -R o+rwX /opt/conda \
 && apt-get update \
 && apt-get install -y --no-install-recommends gdb \
 && rm -rf /var/lib/apt/lists/*
