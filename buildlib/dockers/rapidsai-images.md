# UCXX CI: RAPIDS wrapper images

The UCXX jobs in the openucx/ucx Azure PR pipeline run inside thin wrapper images
built on top of upstream RAPIDS CI images. This directory holds the compose file
and build script that (re)build and push them from `rapidsai-ci-conda.Dockerfile`
and `rapidsai-ci-wheel.Dockerfile`.

| Wrapper image (`ucx/`)                     | RAPIDS base                                            | Used for                   |
|--------------------------------------------|--------------------------------------------------------|----------------------------|
| `rapidsai-ci-conda:<VER>-<REV>`            | `rapidsai/ci-conda:<VER>-latest`                       | conda build + tests        |
| `rapidsai-ci-wheel:<VER>-cuda13-<REV>`     | `rapidsai/ci-wheel:<VER>-cuda<CU13>-rockylinux8-py3.12`| libucxx/ucxx wheels (CUDA 13) |
| `rapidsai-ci-wheel:<VER>-cuda12-<REV>`     | `rapidsai/ci-wheel:<VER>-cuda<CU12>-rockylinux8-py3.12`| libucxx/ucxx wheels (CUDA 12) |

`<VER>` is the RAPIDS CalVer, e.g. `26.08`. `<REV>` is the wrapper revision
(`azp-1`, `azp-2`, ...), new for every rebuild so a pushed tag is never
overwritten under running CI. The script builds all three images with the same
`<REV>`, so it has to be one that none of them has used. The wrappers add a `chmod` so the
non-root UID Azure runs steps as can write (`/opt/conda`, `/pyenv`), `gdb` for
stack capture, and keep the RAPIDS channels out of the jobs (next section). Each
image is a multi-arch manifest (`linux/amd64` + `linux/arm64`);
Azure picks the right arch per agent automatically.

## RAPIDS channels

The in-tree ucxx needs two packages of the RAPIDS channels: `rapids-build-backend`
and its dependency `rapids-dependency-file-generator`. Everything else comes from
conda-forge and PyPI. So that no UCXX job depends on the availability of the
RAPIDS channels:

- the conda image holds both packages in a channel at `/opt/rapids-channels`,
  pinned by version and checksum in `rapidsai-ci-conda.Dockerfile`;
- its `.condarc` maps the `rapidsai` and `rapidsai-nightly` channel names to that
  channel (`custom_channels`), which covers every `conda` and `mamba` call;
- `rattler-build` does not read `.condarc`: the ucxx build scripts pass it the
  channel from `UCXX_RAPIDS_CHANNEL`, which the image sets;
- all three images drop the RAPIDS nightly index from the pip configuration.

A solve that fails on a missing RAPIDS package means the in-tree ucxx started to
need one more: add it to the Dockerfile and rebuild.

## When to rebuild

RAPIDS ships ~every 2 months (CalVer `YY.MM`). We do **not** bump on every release:
the ucxx repo is pinned to a specific ref, so we rebuild these images only when we
intentionally advance that pin and the new ucxx CI scripts need it:

- **new RAPIDS version** - the new ucxx ref targets a newer `<VER>`: new `<VER>`,
  `<REV>` restarts at `azp-1`.
- **refreshed base, same version** - the new ucxx scripts call a tool (e.g. from
  gha-tools) that RAPIDS added to the `<VER>` base images after our wrappers were
  built: same `<VER>`, next `<REV>`.
- **RAPIDS package change** - the new ucxx needs another version of a package in
  the image channel, or one more package: same `<VER>`, next `<REV>`.

The CI images, the ucxx ref, and the in-repo CI scripts move together.

## Prerequisites

- Two builder hosts, one `x86_64` and one `aarch64`, each with Docker + `buildx`.
- `jq` on the host you run on.
- The host you run on must key-auth (non-interactive) ssh to the other host - the
  remote buildkit runs over that ssh context. One direction suffices: run the
  script from whichever host holds the key to the other.
- Harbor `ucx/` push credentials (`HARBOR_UCX_USER` / `HARBOR_UCX_PASSWORD`).

(The specific builder hosts and credential source are environment-specific and are
not committed here - supply them via the environment, see below.)

## Procedure

### 1. Confirm the new RAPIDS base tags exist

The build script preflights this; to check by hand (no login needed):

```sh
VER=26.12
docker manifest inspect rapidsai/ci-conda:${VER}-latest
docker manifest inspect rapidsai/ci-wheel:${VER}-cuda<CU13>-rockylinux8-py3.12
docker manifest inspect rapidsai/ci-wheel:${VER}-cuda<CU12>-rockylinux8-py3.12
```

The build takes the exact CUDA (`<CU12>`/`<CU13>`) and Python versions from the
`BASE_IMAGE` args of `docker-compose-rapidsai.yml` (the build script derives its
preflight from them). If RAPIDS moved a CUDA or Python version, these must be
updated together:

- the `BASE_IMAGE` args in `docker-compose-rapidsai.yml`
- the `BASE_IMAGE` defaults in the two Dockerfiles
- `rapids_cuda_version` / `rapids_py_version` in `pr/main.yml`

### 2. Build + push all three images, multi-arch

One command, run from either builder (the script detects the host arch and appends
the opposite arch over ssh). Set the opposite-arch node endpoint and harbor creds in
the environment:

```sh
RAPIDS_VER=<VER> IMAGE_REV=<REV> \
ARM_NODE=ssh://<user>@<arm-builder> \
HARBOR_UCX_USER=... HARBOR_UCX_PASSWORD=... \
./rapidsai-images-build.sh
```

`ARM_NODE` is for an x86 host; on an arm host pass `X86_NODE` with the x86
builder's ssh endpoint instead.

The script preflights the base tags, refuses to overwrite an existing destination
tag (pick a new `<REV>`), creates a 2-node buildx builder (each node
pinned to its native arch so buildx never falls back to slow QEMU emulation),
logs in to harbor, runs `docker buildx bake --push` (builds both arches on their
native node and writes the manifest in one shot), logs out, and verifies each
pushed tag is multi-arch.

Credential hygiene: pass creds via the environment, never leave them at rest on a
builder. The script logs out on exit.

### 3. Point the pipeline at the new images

Bump the old `<VER>`/`<REV>` to the new one in the only places that reference it
(a same-version refresh only changes `<REV>` in `main.yml`). The
compose needs no edit here: it takes the version from `RAPIDS_VER`.

- `buildlib/dockers/rapidsai-ci-conda.Dockerfile` (`BASE_IMAGE` default, for a build without the compose)
- `buildlib/dockers/rapidsai-ci-wheel.Dockerfile` (`BASE_IMAGE` default, for a build without the compose)
- `buildlib/pr/main.yml` (image tags)

```sh
grep -rn <VER> buildlib/dockers buildlib/pr/main.yml
python3 -c "import yaml; yaml.safe_load(open('buildlib/pr/main.yml'))"
```

## Why multi-arch + buildx

The legacy UCX release images (`docker-compose-<arch>.yml` + `push-release-images.sh`)
build each arch separately and push to per-arch paths (`ucx/x86_64/...`,
`ucx/aarch64/...`), predating good multi-arch tooling. The RAPIDS wrappers use the
modern path: one compose file, built via `docker buildx bake` with the platforms forced on the CLI
against a 2-node native builder, producing a single multi-arch manifest per image -
fewer pipeline container resources (one tag, arch auto-resolved) and one command
instead of a per-arch loop plus manual `imagetools create`.

## Troubleshooting

- **`runc run failed ... can't mask dir /proc/acpi`** - the floating
  `moby/buildkit:buildx-stable-1` image ships a runc that fails on the builders'
  older kernels; the script pins the buildkit image (`BUILDKIT_IMAGE`).
- **`no space left on device` under `/var/lib/buildkit`** - the buildx builder's
  own container volume filled up. `docker buildx rm <builder>` and rerun (the
  script recreates it).
- **arm64 build extremely slow** - it landed on the x86 node's QEMU emulation instead
  of the native arm node. The `--platform` pins in the script prevent this; if you
  build by hand, pin each node to one arch.
- **`docker context create` / ssh fails** - the host you run on can't key-auth to the
  other node. Fix ssh keys first; the remote buildkit runs over that ssh context.
- **manifest shows only one arch after a push** - two causes. A bake by hand
  without `--set '*.platform=...'` builds only the local arch (the compose header
  says why); the script always passes it. Or a node's push didn't complete (seen
  when a backgrounded ssh build was killed early): re-push the missing arch image
  and re-create the manifest (`docker buildx imagetools create`), or run the
  script again with a new `<REV>`.
- **`docker login` 401 on `ucx/` repos** - the cached login is for a different harbor
  project. Re-login with `HARBOR_UCX_USER`.
