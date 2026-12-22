# The default sandbox image has no node. This adds node and Jest on top of it.
# The sandbox has no network, so everything a test run needs must be in the image.
#   docker build -t drydock-sandbox:latest -f docker/sandbox.Dockerfile docker
#   docker build -t drydock-sandbox-js -f plugins/drydock-plugin-js/sandbox.Dockerfile plugins/drydock-plugin-js
# Then:  drydock fix ... --plugin plugins/drydock-plugin-js --image drydock-sandbox-js
# Not yet built or run: treat it as a starting point.
FROM drydock-sandbox:latest
USER root
RUN apt-get update \
    && apt-get install --yes --no-install-recommends nodejs npm \
    && rm -rf /var/lib/apt/lists/* \
    && npm install --global jest@29
USER 1000:1000
