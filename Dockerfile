# FrugalSDCPP in Docker (Linux). The image holds only the system libraries; the program, the models and the pictures
# stay in this folder, which is mounted. See "Docker" in README.md:
#
#   docker build -t frugalsdcpp - < Dockerfile
#   docker run --rm -it --runtime nvidia --gpus all --user "$(id -u):$(id -g)" -p 127.0.0.1:7650:7650 -v "$PWD:/app" frugalsdcpp
FROM debian:13-slim
# libvulkan1 loads the graphics driver: Mesa's for AMD, NVIDIA's own comes from the host and needs the X11 / EGL libraries.
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates libvulkan1 mesa-vulkan-drivers libx11-6 libxext6 libegl1 \
    && rm -rf /var/lib/apt/lists/*
# "graphics" brings NVIDIA's Vulkan driver into the container; "utility" brings nvidia-smi.
# --runtime nvidia is needed for Vulkan: --gpus all alone leaves out its driver file (nvidia_icd.json) and /dev/dri.
ENV NVIDIA_DRIVER_CAPABILITIES=all HOME=/tmp
WORKDIR /app
EXPOSE 7650
CMD ["/app/FrugalSDCPP", "ui", "-open=false", "-addr", "0.0.0.0:7650"]
