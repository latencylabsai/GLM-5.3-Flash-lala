FROM vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34
ARG EXL3_REVISION
ARG EXL3_BUILD_JOBS=2
ENV CUDA_HOME=/usr/local/cuda
RUN apt-get update && apt-get install -y --no-install-recommends git patch python3.12-dev \
    && rm -rf /var/lib/apt/lists/*
COPY exllamav3-consistent-decode.patch /tmp/lala-exl3.patch
RUN test -n "${EXL3_REVISION}" \
    && git init /tmp/exllamav3 \
    && git -C /tmp/exllamav3 fetch --depth=1 https://github.com/turboderp-org/exllamav3.git "${EXL3_REVISION}" \
    && git -C /tmp/exllamav3 checkout --detach FETCH_HEAD \
    && git -C /tmp/exllamav3 apply /tmp/lala-exl3.patch \
    && python3 -m pip install --break-system-packages --no-cache-dir 'ninja==1.13.2' 'marisa-trie==1.4.1' \
    && CPATH=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/include \
       TORCH_CUDA_ARCH_LIST=12.1a MAX_JOBS="${EXL3_BUILD_JOBS}" python3 -m pip install --break-system-packages --no-cache-dir --no-build-isolation --no-deps /tmp/exllamav3 \
    && rm -rf /tmp/exllamav3
COPY plugin/ /opt/lala/plugin/
COPY patch-vllm-wsl.py cuda-check.py /opt/lala/
COPY vllm-glm-exl3-v032.patch /tmp/lala-vllm.patch
RUN cd /usr/local/lib/python3.12/dist-packages \
    && patch --batch --fuzz=0 -p1 < /tmp/lala-vllm.patch \
    && python3 /opt/lala/patch-vllm-wsl.py \
    && python3 -m pip install --break-system-packages --no-cache-dir --no-build-isolation --no-deps /opt/lala/plugin \
    && python3 -c 'import torch, exllamav3_ext; assert torch.__version__ == "2.13.0+cu130"; assert exllamav3_ext.lala_consistent_decode_version == 1'
ENV VLLM_PLUGINS=calypso_exl3 \
    EXL3_CPU_STAGING=1 \
    EXL3_FUSED_MOE=1 \
    EXL3_FUSED_MOE_PREFILL=1 \
    EXL3_MIXED_K_UNIFIED=0 \
    EXL3_INT8_GEMV=0 \
    LALA_EXL3_CONSISTENT=1
ENTRYPOINT ["vllm", "serve"]
