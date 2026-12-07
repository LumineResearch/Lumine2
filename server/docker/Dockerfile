ARG CUDA_BASE=nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04

# A named build context may replace this stage with a local wheel directory.
FROM scratch AS wheelhouse
COPY pyproject.toml /placeholder

FROM ${CUDA_BASE}

ARG OFFLINE_WHEELS=0

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    UV_PYTHON_INSTALL_DIR=/opt/lumine2-python \
    VIRTUAL_ENV=/opt/venv \
    PYTHON_BIN=/opt/venv/bin/python \
    PATH=/opt/venv/bin:/usr/local/bin:/usr/local/cuda/bin:${PATH} \
    ATTENTION_BACKEND=portable \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN if ! command -v c++ >/dev/null || ! command -v curl >/dev/null \
        || ! test -f /etc/ssl/certs/ca-certificates.crt; then \
        apt-get update \
        && apt-get install -y --no-install-recommends ca-certificates curl build-essential \
        && rm -rf /var/lib/apt/lists/*; \
    fi \
    && if ! command -v uv >/dev/null; then \
        curl --fail --location --silent --show-error https://astral.sh/uv/install.sh -o /tmp/install-uv.sh \
        && UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh /tmp/install-uv.sh \
        && rm /tmp/install-uv.sh; \
    fi \
    && uv venv --python 3.13 --managed-python "$VIRTUAL_ENV" \
    && python -m ensurepip

WORKDIR /opt/lumine2/server
COPY pyproject.toml README.md LICENSE start.sh ./
COPY sash ./sash

# Use the project's pinned dependencies and its portable Triton backends.
# The Linux flash-attn and causal-conv1d extensions need lengthy GPU-specific builds.
RUN --mount=type=bind,from=wheelhouse,target=/wheelhouse,readonly \
    if [ "$OFFLINE_WHEELS" = 1 ]; then \
        export PIP_NO_INDEX=1 PIP_FIND_LINKS=/wheelhouse; \
    fi \
    && if [ "$OFFLINE_WHEELS" = 1 ]; then \
        python -m pip install --no-cache-dir 'setuptools>=77,<82' wheel packaging; \
    else \
        python -m pip install --no-cache-dir --upgrade pip 'setuptools>=77,<82' wheel packaging; \
    fi \
    && if [ "$OFFLINE_WHEELS" = 1 ]; then \
        python -m pip install --no-cache-dir torch==2.12.0+cu130 torchvision==0.27.0+cu130; \
    else \
        python -m pip install --no-cache-dir torch==2.12.0+cu130 torchvision==0.27.0+cu130 \
            --extra-index-url https://download.pytorch.org/whl/cu130; \
    fi

RUN python - <<'PY' > /tmp/sash-requirements.txt
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
excluded = {"torch", "torchvision", "flash-attn", "causal-conv1d"}
for dependency in project["project"]["dependencies"]:
    requirement = Requirement(dependency)
    if requirement.name not in excluded and (
        requirement.marker is None or requirement.marker.evaluate()
    ):
        print(dependency)
PY

RUN --mount=type=bind,from=wheelhouse,target=/wheelhouse,readonly \
    if [ "$OFFLINE_WHEELS" = 1 ]; then \
        export PIP_NO_INDEX=1 PIP_FIND_LINKS=/wheelhouse; \
    fi \
    && python -m pip install --no-cache-dir -r /tmp/sash-requirements.txt ninja \
    && python -m pip install --no-cache-dir --no-build-isolation --no-deps -e . \
    && python -m sash.check_install --imports-only \
    && rm /tmp/sash-requirements.txt

ENV HF_HOME=/cache/huggingface \
    XDG_CACHE_HOME=/cache/xdg \
    TORCH_EXTENSIONS_DIR=/cache/torch-extensions \
    TRITON_CACHE_DIR=/cache/triton \
    CUDA_CACHE_PATH=/cache/cuda \
    TMPDIR=/cache/tmp

EXPOSE 8000
ENTRYPOINT ["bash", "start.sh"]
CMD ["--idle-reset-secs", "3600", "--log-file", "/dev/null"]
