# syntax=docker/dockerfile:1
#
# antchonk-linux-nvidia — antchonk's fast `ncx` engine on Linux for NVIDIA sm_86 (RTX 30 series).
#
# Compilation time is minimized by taking from upstream:
#   * RUNTIME base = upstream's prebuilt Strata image ghcr.io/niko1221/strata:0.2.47-cuda13
#     (bundles Python 3.12 Terminal, serve/server.py, nemochonk_tokenizer, gguf_reader and
#      the CUDA 13 runtime libraries -> zero upstream compilation, zero model downloads)
#   * BUILDER = matching CUDA 13.0.0 devel image; shallow-fetches ONLY antchonk at a pinned
#     commit and compiles ONLY the `ncx` target for a single architecture (-DCMAKE_CUDA_ARCHITECTURES=86)
#     with ccache (warmed by the GitHub Actions cache-from/cache-to layers).
#
# Run (host needs NVIDIA driver 580+ and the NVIDIA Container Toolkit):
#   docker run -d --gpus all -p 127.0.0.1:8093:8093 \
#     --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 120 \
#     -v /path/to/models:/models:ro -v antchonk-data:/data \
#     -e MODEL_PATH=/models/your-IQ2_S.gguf \
#     ghcr.io/yakuza8702/antchonk-linux-nvidia:sm86

ARG UPSTREAM_STRATA_TAG=0.2.47-cuda13
ARG CUDA_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04
ARG ANTCHONK_REV=c9923d96a4a44626e8daad0a3352f8851f4bff6d
ARG CUDA_ARCH=86

# ---------- 1. compile ONLY antchonk's ncx engine, single sm_86 target ----------
FROM ${CUDA_IMAGE} AS builder
ARG ANTCHONK_REV
ARG CUDA_ARCH
ENV DEBIAN_FRONTEND=noninteractive CCACHE_DIR=/ccache
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake ccache git ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
# Shallow fetch by pinned SHA (antchonk 0.3.1 = release with the fast GSQ-RCO kernels).
RUN mkdir antchonk && cd antchonk \
    && git init -q \
    && git remote add origin https://github.com/Makdok/antchonk.git \
    && git fetch --depth 1 origin "${ANTCHONK_REV}" \
    && git checkout -q FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${ANTCHONK_REV}"

RUN cmake -S /src/antchonk/engine/src/nemochonk -B /src/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
      -DCMAKE_C_COMPILER_LAUNCHER=ccache \
      -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
      -DNEMOCHONK_PTXAS_VERBOSE=ON \
    && cmake --build /src/build -j "$(nproc)" --target ncx \
    && install -Dm755 /src/build/ncx /out/strata-nemochonk \
    && install -Dm644 /src/antchonk/rtx/experts.profile /out/experts.profile

# ---------- 2. runtime: upstream prebuilt Strata image (no upstream compilation) ----------
FROM ghcr.io/niko1221/strata:${UPSTREAM_STRATA_TAG}
ARG UPSTREAM_STRATA_TAG
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8

# Reuse upstream's bundled Terminal (/opt/strata/terminal) for serve/server.py,
# nemochonk_tokenizer and gguf_reader; symlink so tokenizer_from_gguf.py finds it.
# Also reuse CUDA 13 runtime .so files (libcudart.so.13, libcublas.so.13, ...) from
# upstream's bundled engine package — no second copy of the CUDA libraries.
RUN set -e; \
    mkdir -p /opt/antchonk/rtx /data/state /models; \
    ln -sfn /opt/strata/terminal /opt/antchonk/terminal; \
    pkg=$(find /opt/strata/components/engine -maxdepth 1 -type d -name '*-cuda13' | head -n1); \
    [ -n "$pkg" ] || { echo "upstream cuda13 engine package not found" >&2; exit 1; }; \
    ln -sfn "$pkg" /opt/antchonk/cuda-libs
ENV LD_LIBRARY_PATH=/opt/antchonk/cuda-libs
# Named strata-nemochonk so upstream v0.2.47's nemochonk_kind.is_nemochonk_exe()
# (EXE_PREFIX = "strata-nemochonk") enables the full NemoChonk dialect and in-process vision.
COPY --from=builder /out/strata-nemochonk /opt/antchonk/strata-nemochonk
COPY --from=builder /out/experts.profile /opt/antchonk/experts.profile
COPY tokenizer_from_gguf.py /opt/antchonk/rtx/tokenizer_from_gguf.py
COPY antchonk-entrypoint.sh /opt/antchonk/entrypoint.sh
# No GPU on the build runner: libcuda.so.1 comes from the host driver at runtime,
# so verify the binary's dynamic libraries instead of executing it here.
RUN set -e; chmod 755 /opt/antchonk/entrypoint.sh; \
    test -f /opt/strata/terminal/serve/server.py; \
    test -f /opt/strata/terminal/tools/nemochonk_tokenizer.py; \
    missing=$(ldd /opt/antchonk/strata-nemochonk | grep "not found" | grep -v -E 'libcuda\.so|libnvidia' || true); \
    if [ -n "$missing" ]; then echo "unresolved libraries: $missing" >&2; exit 1; fi; \
    echo "antchonk ncx (sm_86) OK; libcuda.so.1 comes from the host driver"

VOLUME ["/data", "/models"]
EXPOSE 8093
ENTRYPOINT ["/opt/antchonk/entrypoint.sh"]
