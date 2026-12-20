FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/cache/hf HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 git make && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install torch --extra-index-url https://download.pytorch.org/whl/cpu && pip install -e ".[all]"
COPY configs ./configs
COPY data/README.md data/README.md
COPY data/sample ./data/sample
COPY tests ./tests
COPY Makefile ./
# model weights and raw data are NOT baked into the image: mount /cache/hf and /app/data/raw as volumes
VOLUME ["/cache/hf", "/app/data/raw", "/app/artifacts"]
CMD ["ffm", "demo"]
