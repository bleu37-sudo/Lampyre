FROM caddy:2.10-alpine AS caddy
FROM cloudflare/cloudflared:latest AS cloudflared
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ARG TORCH_CUDA_INDEX=cu124
ARG TORCH_VERSION=2.6.0
ARG TORCHVISION_VERSION=0.21.0

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV LAMPYRE_HOST=0.0.0.0
ENV LAMPYRE_PORT=38888
ENV LAMPYRE_NO_BROWSER=1
ENV LAMPYRE_DISABLE_SOURCE_FILTERS=1
ENV LAMPYRE_IN_DOCKER=1
ENV HF_HUB_DISABLE_XET=1
ENV PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

WORKDIR /app

COPY --from=caddy /usr/bin/caddy /usr/local/bin/caddy
COPY --from=cloudflared /usr/local/bin/cloudflared /usr/local/bin/cloudflared

COPY requirements.txt constraints.txt constraints-cu124.txt constraints-cu128.txt /tmp/

RUN python -m pip install --no-cache-dir --upgrade pip \
    && if [ "${TORCH_CUDA_INDEX}" != "cu124" ]; then \
        python -m pip install --no-cache-dir --force-reinstall \
            --index-url "https://download.pytorch.org/whl/${TORCH_CUDA_INDEX}" \
            "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}"; \
       fi \
    && python -m pip install --no-cache-dir \
        -r /tmp/requirements.txt \
        -c /tmp/constraints.txt \
        -c "/tmp/constraints-${TORCH_CUDA_INDEX}.txt"

COPY . /app

EXPOSE 8080
VOLUME ["/app/data"]

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=10 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:38888/api/status', timeout=3)" || exit 1

CMD ["python", "/app/docker_entrypoint.py"]
