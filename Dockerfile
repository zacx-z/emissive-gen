# emissive-gen pipeline image (design §8.2).
#
# The GPU inference engine (ComfyUI) is expected to run in its own container/process;
# point the CLI at it with --comfy-url (or COMFY_URL). This image provides Blender
# (headless, CPU Cycles/Metal-less CUDA build) and the Python orchestrator.
#
#   docker build -t emissive-gen .
#   docker run --rm --gpus all -v "$PWD/assets:/data" emissive-gen \
#       emissive run /data/mech.glb --comfy-url http://comfyui:8188 --output-dir /data/out

FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1

# Blender (apt build on Ubuntu 22.04 is 3.x; install the official 4.2+ tarball instead)
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-opencv libgl1-mesa-glx libxi6 libxxf86vm1 libxfixes3 libxrender1 \
        git curl ca-certificates xz-utils && \
    rm -rf /var/lib/apt/lists/* && \
    BLENDER_VERSION=4.2.9 && \
    curl -fsSL "https://download.blender.org/release/Blender${BLENDER_VERSION%.*}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
        -o /tmp/blender.tar.xz && \
    tar -xf /tmp/blender.tar.xz -C /opt && rm /tmp/blender.tar.xz && \
    ln -s "/opt/blender-${BLENDER_VERSION}-linux-x64/blender" /usr/local/bin/blender

WORKDIR /workspace
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip3 install --no-cache-dir .

ENV BLENDER_PATH=/usr/local/bin/blender COMFY_URL=http://127.0.0.1:8188
ENTRYPOINT ["emissive"]
CMD ["--help"]
