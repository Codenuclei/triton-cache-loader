# Production container image for serving Triton-backed workloads with
# architecture-synchronized preloaded caches and strict pre-flight verification.
#
# Build (with optional pre-baked arch-indexed bundles under ./bundles):
#   docker build -f deploy/Dockerfile -t triton-serving:latest .
#
# Run (mounting host/node-local NVMe cache or pointing to remote bundle store):
#   docker run --gpus all \
#     -v /mnt/nvme/triton-cache:/var/cache/triton \
#     -e TRITON_CACHE_LOADER_REMOTE=https://artifacts.internal/triton-bundles \
#     triton-serving:latest python -m your_serving_app

ARG BASE_IMAGE=nvidia/cuda:12.4.1-runtime-ubuntu22.04
FROM ${BASE_IMAGE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Ensure Python >= 3.10 is present (no-op on images that already bundle it)
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/local/bin/python

WORKDIR /opt/triton-cache-loader

# Install triton-cache-loader (registers _triton_cache_loader_hook.pth in site-packages)
COPY pyproject.toml README.md ./
COPY src ./src
RUN python3 -m pip install --no-cache-dir .

# Optional: bake pre-warmed arch-indexed bundles (<store_dir>/<arch_id>/manifest.json)
# into the image. If omitted or overridden at runtime, mount /opt/triton-cache-store
# or set TRITON_CACHE_LOADER_REMOTE.
RUN mkdir -p /opt/triton-cache-store /var/cache/triton
# COPY bundles/ /opt/triton-cache-store/

# Strict production defaults:
# - Hydrate to /var/cache/triton (override with node-local NVMe mount in K8s)
# - fail_on_miss guarantees zero runtime autotuning stalls in production
# - strict sync policy aborts startup on arch/SM/driver/Triton drift
ENV TRITON_CACHE_LOADER_STORE=/opt/triton-cache-store \
    TRITON_CACHE_DIR=/var/cache/triton \
    TRITON_CACHE_MANAGER=triton_cache_loader.hooks.triton_manager:ArchSyncedCacheManager \
    TRITON_CACHE_LOADER_MODE=fail_on_miss \
    TRITON_CACHE_LOADER_SYNC_POLICY=strict \
    TRITON_CACHE_LOADER_VERIFY_SHA256=1 \
    TRITON_CACHE_LOADER_EXACT_TRITON=1 \
    TRITON_CACHE_LOADER_AUTO_PRELOAD=1

# Pre-flight entrypoint:
# 1. Hydrates matching arch bundle into TRITON_CACHE_DIR (from local or remote store).
# 2. Enforces `triton-cache-loader health --policy strict` before exec'ing the server.
RUN cat <<'EOF' > /usr/local/bin/triton-cache-entrypoint.sh
#!/usr/bin/env bash
set -euo pipefail

echo "[triton-cache-loader] Probing node topology..."
triton-cache-loader probe --json

echo "[triton-cache-loader] Hydrating TRITON_CACHE_DIR=${TRITON_CACHE_DIR}..."
triton-cache-loader preload \
  --store "${TRITON_CACHE_LOADER_STORE}" \
  --cache-dir "${TRITON_CACHE_DIR}" \
  ${TRITON_CACHE_LOADER_REMOTE:+--remote "${TRITON_CACHE_LOADER_REMOTE}"}

echo "[triton-cache-loader] Running strict execution sync health gate..."
triton-cache-loader health --policy strict

exec "$@"
EOF
RUN chmod +x /usr/local/bin/triton-cache-entrypoint.sh

ENTRYPOINT ["/usr/local/bin/triton-cache-entrypoint.sh"]
CMD ["triton-cache-loader", "doctor"]
