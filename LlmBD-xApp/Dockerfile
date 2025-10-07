###############################################################################
#  Base image – CUDA runtime + Debian user-land (works with NVIDIA k8s device plugin)
###############################################################################
#FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS base
FROM nvidia/cuda:11.8.0-base-ubuntu20.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        wget curl ca-certificates build-essential gcc g++ git \
        && rm -rf /var/lib/apt/lists/*

###############################################################################
#  RMR (same as before, but on Ubuntu 22.04)
###############################################################################
ARG RMRVERSION=4.9.0
RUN wget -q https://packagecloud.io/o-ran-sc/release/packages/debian/stretch/rmr_${RMRVERSION}_amd64.deb/download.deb -O /tmp/rmr.deb \
 && dpkg -i /tmp/rmr.deb || true && rm /tmp/rmr.deb \
 && wget -q https://packagecloud.io/o-ran-sc/release/packages/debian/stretch/rmr-dev_${RMRVERSION}_amd64.deb/download.deb -O /tmp/rmr-dev.deb \
 && dpkg -i /tmp/rmr-dev.deb || true && rm /tmp/rmr-dev.deb

ENV LD_LIBRARY_PATH=/usr/local/lib:/usr/local/lib64

###############################################################################
#  Python & LLM stack
###############################################################################
# ► Miniconda (kept for parity with your former image)
RUN curl -sLo /tmp/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-py311_24.3.0-0-Linux-x86_64.sh && \
    bash /tmp/miniconda.sh -b -p /opt/conda && rm /tmp/miniconda.sh
ENV PATH=/opt/conda/bin:$PATH
# make conda quieter & faster
RUN conda config --set always_yes yes --set changeps1 no && conda clean -afy

# ► GPU PyTorch + vLLM (0.8.x needs Torch 2.3 + CUDA 12.1)
RUN pip install --upgrade pip \
 && pip install --extra-index-url https://download.pytorch.org/whl/cu121 \
        "torch==2.3.1+cu121" \
 && pip install "vllm[serve]==0.6.3.post1"

###############################################################################
#  xApp code – copy then pip-install in editable mode
###############################################################################
WORKDIR /workspace
COPY setup.py LICENSE /workspace/
COPY src/          /workspace/src
COPY init/         /workspace/init
RUN pip install -e .

###############################################################################
#  Runtime ENV
###############################################################################
ENV PYTHONUNBUFFERED=1 \
    RMR_SEED_RT=/opt/route/test_route.rt \
    DBAAS_SERVICE_PORT=6379 \
    DBAAS_SERVICE_HOST=service-ricplt-dbaas-tcp.ricplt.svc.cluster.local \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

ENV PYTHONPATH=/workspace/src:$PYTHONPATH
ENV CONFIG_FILE=/workspace/init/config-file.json

COPY init/test_route.rt /opt/route/test_route.rt

###############################################################################
#  Entrypoint
###############################################################################
#CMD ["python", "-m", "run_xapp"]
CMD ["run-xapp.py"]

