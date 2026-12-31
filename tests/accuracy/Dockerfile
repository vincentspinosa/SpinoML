# Reproducible accuracy environment (Proving scientific accuracy).
#   docker build -f tests/accuracy/Dockerfile -t spinoml-accuracy .
#   docker run --rm spinoml-accuracy                                   # every test
#   docker run --rm spinoml-accuracy npm run accuracy -- --engine models --component mlp
# Python 3.10.12 and the exact packages of tests/accuracy/requirements.lock (PyTorch: the CPU build),
# Node 22 and the exact npm packages of package-lock.json.
FROM node:22.12.0-bookworm-slim AS node

FROM python:3.10.12-slim-bookworm
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx
WORKDIR /spinoml
COPY tests/accuracy/requirements.lock tests/accuracy/requirements.lock
RUN python3 -m pip install --no-cache-dir -r tests/accuracy/requirements.lock \
      --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run asbuild && npm run package:build
ENV SPINOML_PYTHON=/usr/local/bin/python3
CMD ["npm", "run", "accuracy"]
