# The image for sandboxed runs: Python plus what the tools call (git, pytest).
# The sandbox has no network, so anything a test run needs must be in the image.
# Build once:  docker build -t drydock-sandbox:latest -f docker/sandbox.Dockerfile docker
# Then use:    SandboxPolicy(image="drydock-sandbox:latest")
FROM python:3.12-slim
RUN apt-get update \
    && apt-get install --yes --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pytest ruff
USER 1000:1000
WORKDIR /workspace
