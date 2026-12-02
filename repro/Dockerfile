# Starting point for running the submitted agent inside the challenge image.
# NOT BUILT OR TESTED BY US: our machine is aarch64 and the challenge image is amd64-only. What we
# actually ran is described by repro/env/* (native Python 3.13 / CUDA 13 / Habitat-Sim 0.1.7).
#
#   docker build -f repro/Dockerfile -t neurostars-havln .
#   docker run --gpus all --rm -v /path/to/havln2:/data/havln2 -v /path/to/weights:/work/weights \
#       -v /path/to/out:/out neurostars-havln bash -lc 'repro/collect_data.sh && repro/infer_test.sh /out/test'
#
# Simulator workers (scripts/run_lwsp.py, lwsp/*) run in the image's own environment (havlnce,
# Habitat-Sim/Lab 0.1.7); they need numpy, scipy, torch and Pillow, which that environment has.
# The PanoVLN server and the rewriter need transformers 5.5 / peft 0.18.1 / torch 2.x, so they get
# their own Python 3.12 environment (PYNAV). The two talk over a local socket (pickled numpy arrays):
# keep numpy < 2 in both.
FROM ghcr.io/jostarxiong/havln-challenge-2026@sha256:e1a0544f66beaf5218cc9df63da51b4a1a22a6bf0471ca0c2f75e81ee02a6556

# Pick the torch wheel index that matches the host driver (cu126 needs driver >= 560, cu121 >= 530).
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126
RUN curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /usr/local bin/micromamba \
 && /usr/local/bin/micromamba create -y -p /opt/nav -c conda-forge python=3.12 git \
 && /opt/nav/bin/pip install --no-cache-dir torch torchvision --index-url ${TORCH_INDEX} \
 && /opt/nav/bin/pip install --no-cache-dir "numpy<2" transformers==5.5.0 peft==0.18.1 accelerate==1.13.0 \
      timm==1.0.31 einops==0.8.2 omegaconf==2.4.0 safetensors==0.8.0 tokenizers==0.22.2 \
      huggingface_hub==1.33.0 pillow

COPY . /opt/neurostars
WORKDIR /opt/neurostars
# repro/config.sh defaults expect $W/data, $W/rt/app and $W/rt/havln-challenge: point them at the image.
RUN mkdir -p /work/rt && ln -s /data/havln2 /work/data && ln -s /app /work/rt/app \
 && ln -s /opt/havln-challenge /work/rt/havln-challenge
ENV ENV_SETUP="" \
    W=/work \
    PY="/opt/conda/envs/havlnce/bin/python" \
    PYNAV="/opt/nav/bin/python" \
    PYPANO="" \
    RUNTIME_CONFIG=/app/config/challenge_submission.yaml \
    DATA_ROOT=/data/havln2 \
    HAVLN_SRC=/work/src/HA-VLN
