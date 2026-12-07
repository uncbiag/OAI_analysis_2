# oai-analysis with CUDA PyTorch, the ITK 5 modules and the network weights, ready to run offline.
#
# Build, from the repository root (setuptools-scm gives the version from git, as pip install would):
#   pip install setuptools-scm
#   docker build -t oai-analysis:$(git rev-parse --short HEAD) \
#     --build-arg VERSION=$(python -m setuptools_scm) --build-arg GIT_COMMIT=$(git rev-parse HEAD) .
# Run one image (the NVIDIA Container Toolkit is needed for --gpus). --user makes the outputs yours:
#   docker run --gpus all --user $(id -u):$(id -g) -v /data:/data oai-analysis:TAG /data/IMAGE /data/out left
# Run a project:
#   docker run --gpus all --user $(id -u):$(id -g) -v /data:/data oai-analysis:TAG run /data/oai_projects/pilot
# See docs/install.md#docker for recording the image digest in provenance.

FROM python:3.11-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

# VTK needs the X11 and OpenGL client libraries even without a display
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libx11-6 libxext6 libxrender1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# The CUDA build of PyTorch; its wheels carry the CUDA libraries, so the host only needs the NVIDIA driver.
# cu132 runs on drivers 580 and newer and supports GPUs up to the RTX 50 series. torchvision (for icon_registration)
# comes from the same index: from PyPI it can need a newer torch, which pip would install over this one.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu132
RUN pip install torch torchvision --index-url ${TORCH_INDEX_URL}

# The dependencies on their own, so a change to the code does not reinstall them
COPY pyproject.toml /src/
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('/src/pyproject.toml', 'rb'))['project']['dependencies']))" \
        > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# Network weights in the image, so it runs without internet access. data.py needs only pooch, so it runs on its own,
# and a change to the rest of the code does not download the weights again.
ENV OAI_ANALYSIS_DATA=/opt/oai-analysis-data
COPY oai_analysis/data.py /tmp/oai_analysis_data.py
RUN cd /tmp && python -c "import oai_analysis_data as d; d.models_dir(); d.unigradicon_weights(); d.gradicon_knee_weights()" \
    && rm /tmp/oai_analysis_data.py \
    && chmod -R a+rwX ${OAI_ANALYSIS_DATA}

# The version comes from git tags, and the build context has no .git, so the build passes it in (PEP 440)
ARG VERSION=0.0.0+unknown
ARG GIT_COMMIT=
COPY README.md LICENSE /src/
COPY oai_analysis /src/oai_analysis
RUN SETUPTOOLS_SCM_PRETEND_VERSION=${VERSION} pip install --no-deps /src \
    && pip check \
    && pip freeze > /opt/pip-freeze.txt \
    && rm -rf /src

# Recorded in each step's provenance.json (provenance.software() and provenance.container()).
# HOME is writable by any user, for `docker run --user` (matplotlib and torch keep caches there).
ENV OAI_ANALYSIS_IMAGE=oai-analysis:${VERSION} \
    OAI_ANALYSIS_GIT_COMMIT=${GIT_COMMIT} \
    MPLBACKEND=Agg \
    HOME=/tmp

RUN useradd --no-create-home --home-dir /tmp oai
USER oai
WORKDIR /data
ENTRYPOINT ["oai-analysis"]
CMD ["--help"]
