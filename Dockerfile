FROM condaforge/miniforge3:24.11.3-2

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# Single env holding both the MCP server and the RhoDesign model stack.
# Sync tools import the scripts in-process (server env); async jobs run
# /app/env_py39/bin/python (src/jobs/manager.py), so env_py39 is a symlink to the same env.
# PyTorch CUDA wheels bundle their own CUDA runtime; run with `--gpus all` for device>=0.
RUN mamba create -y -p /app/env python=3.10 pip && mamba clean -afy \
    && ln -s /app/env /app/env_py39
RUN /app/env/bin/pip install --no-cache-dir \
      torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
RUN /app/env/bin/pip install --no-cache-dir \
      torch_scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.4.0+cu121.html \
    && /app/env/bin/pip install --no-cache-dir \
      torch_geometric==2.6.1 biotite==0.39.0 "numpy<2" scipy tqdm \
      fastmcp==2.14.1 "mcp<2" pydantic-settings loguru==0.7.3 \
    && /app/env/bin/python -c "import torch, torch_scatter, torch_geometric, biotite.structure, fastmcp; print('imports ok', torch.__version__)"

# RhoDesign source (scripts add repo/RhoDesign/src to sys.path), pinned commit
ARG RHODESIGN_COMMIT=70b34f28ae8bb28afd46fc311988ea81dd509af1
RUN for i in 1 2 3; do git clone https://github.com/ml4bio/RhoDesign /app/repo/RhoDesign && break; rm -rf /app/repo/RhoDesign; sleep 5; done \
    && git -C /app/repo/RhoDesign checkout ${RHODESIGN_COMMIT} \
    && rm -rf /app/repo/RhoDesign/.git /app/repo/RhoDesign/data /app/repo/RhoDesign/analysis_notebooks

# Bake the two RhoDesign checkpoints (authors' Google Drive) at the relative paths the
# scripts load from (cwd=/app): checkpoint/ss_apexp_best.pth, checkpoint/no_ss_apexp_best.pth
RUN /app/env/bin/pip install --no-cache-dir gdown==5.2.0 \
    && mkdir -p /app/checkpoint && cd /app/checkpoint \
    && /app/env/bin/gdown -q 12Po9i7utgj5GVqilJvpzzf3-H251NlN0 -O checkpoint.tar.gz \
    && /app/env/bin/gdown -q 1QgtijCfvgqFOu1flbBZjXqDLLRGGTT8t -O no_ss_apexp_best.pth \
    && echo "23992bf5856f3c032cd47bd967312b70ea164a535ee9d497c36393b490df5a9b  checkpoint.tar.gz" | sha256sum -c - \
    && echo "2302a4590c9757dbe6c54ff9e2a44bb4fdfabe1c85ceb7a023f831a44c01a16e  no_ss_apexp_best.pth" | sha256sum -c - \
    && tar xzf checkpoint.tar.gz --no-same-owner && rm checkpoint.tar.gz \
    && chmod a+r /app/checkpoint/*.pth \
    && /app/env/bin/pip uninstall -y gdown

COPY --chmod=a+rX src/ ./src/
COPY --chmod=a+rX scripts/ ./scripts/
COPY --chmod=a+rX configs/ ./configs/
COPY --chmod=a+rX examples/ ./examples/

# src/jobs/manager.py requires jobs/ to be owned by the server user and not
# group/other-writable, so the server creates /app/jobs itself at startup.
RUN mkdir -p /app/results /app/tmp \
    && chmod a+rwx /app /app/results /app/tmp

ENV HOME=/tmp \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torch_cache \
    PATH=/app/env/bin:$PATH
ENTRYPOINT []
CMD ["/app/env/bin/python", "src/server.py"]
