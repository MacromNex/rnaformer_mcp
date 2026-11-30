FROM condaforge/miniforge3:24.11.3-2

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# Single env (/app/env): MCP server + RNAformer stack. Jobs run bare "python" (resolved via PATH).
# PyTorch CUDA wheels bundle their own CUDA runtime; scripts use CUDA when available.
# flash-attn is optional upstream (detected via pkg_resources) and is not installed.
RUN mamba create -y -p /app/env python=3.10 pip && mamba clean -afy
RUN /app/env/bin/pip install --no-cache-dir \
      torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
RUN /app/env/bin/pip install --no-cache-dir \
      fastmcp==2.14.1 "mcp<2" loguru==0.7.3 "numpy==1.26.4" pandas==2.3.3 scipy pyyaml==6.0.3 \
      tqdm==4.67.1 tabulate einops==0.8.1 rotary-embedding-torch==0.8.9 loralib==0.1.2 \
      pytorch-lightning==2.0.4 "setuptools<81"

# RNAformer source (scripts add repo/RNAformer to sys.path), pinned commit
ARG RNAFORMER_COMMIT=196e7dea01e5446cfbcb9e9b594cd10a8b537372
RUN for i in 1 2 3; do git clone https://github.com/automl/RNAformer /app/repo/RNAformer && break; sleep 5; done \
    && git -C /app/repo/RNAformer checkout ${RNAFORMER_COMMIT} \
    && rm -rf /app/repo/RNAformer/.git

# Bake the 4 RNAformer 32M checkpoints + configs at the path the predictor reads
# (examples/models/, relative to MCP_ROOT=/app), from the official Freiburg URLs.
# The *_biophysical_model.* symlinks match the filenames scripts/rna_model_manager.py checks.
ARG URL=https://ml.informatik.uni-freiburg.de/research-artifacts/RNAformer/models
RUN mkdir -p /app/examples/models && cd /app/examples/models \
    && for m in intra_family_finetuned inter_family_finetuned biophysical bprna; do \
         wget -q --tries=3 ${URL}/RNAformer_32M_state_dict_${m}.pth \
         && wget -q --tries=3 ${URL}/RNAformer_32M_config_${m}.yml || exit 1; done \
    && printf '%s\n' \
       "d357c43e991cb44617e2f2733cbb090abfcaf56f63ef7b2142013232e07bf9c3  RNAformer_32M_state_dict_intra_family_finetuned.pth" \
       "bd99f8d72084af52a368a527e6394626a98e6dd132e8f7b37d6bd1b258c34a0b  RNAformer_32M_state_dict_inter_family_finetuned.pth" \
       "bd3c90c97893bc47597305f20400adf87a4a352907598d12556000a9a6b6cc8f  RNAformer_32M_state_dict_biophysical.pth" \
       "b2775613e9addafe30d17f7152dc985e8381826842d5d5056030006adfad6769  RNAformer_32M_state_dict_bprna.pth" \
       "7f2e2a76aec247f3e467a54c173e02d1758f1b9ac14875f492219b5106e751d8  RNAformer_32M_config_intra_family_finetuned.yml" \
       | sha256sum -c - \
    && ln -s RNAformer_32M_state_dict_biophysical.pth RNAformer_32M_state_dict_biophysical_model.pth \
    && ln -s RNAformer_32M_config_biophysical.yml RNAformer_32M_config_biophysical_model.yml

COPY --chmod=a+rX src/ ./src/
COPY --chmod=a+rX scripts/ ./scripts/
COPY --chmod=a+rX configs/ ./configs/
COPY --chmod=a+rX examples/ ./examples/

# examples/models is writable so manage_rna_models(action="download") can add files
RUN mkdir -p /app/jobs /app/results /app/tmp \
    && chmod a+rwx /app/jobs /app/results /app/tmp /app/examples/models /app/examples/data

ENV HOME=/tmp \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torch_cache \
    PATH=/app/env/bin:$PATH
ENTRYPOINT []
CMD ["/app/env/bin/python", "src/server.py"]
