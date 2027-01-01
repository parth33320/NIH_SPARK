FROM --platform=linux/amd64 python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    SPARK_INDEX_DIR=/index \
    SPARK_MODEL_BACKEND=real \
    SPARK_MODELS_DIR=/models
WORKDIR /app
# Dependencies are installed at BUILD time; the running container needs no network.
COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt
COPY common/ /app/common/
COPY dbgap/ /app/dbgap/
COPY pubmed/ /app/pubmed/
COPY configs/ /app/configs/
COPY scripts/ /app/scripts/
# Models: run `python -m scripts.stage_models` first. It copies ONE weight format per model (model.safetensors plus the
# config / tokenizer files) into ./models, about 1 GB instead of 4.4 GB of duplicate formats. .dockerignore guards this too.
# (FAQ A4.15 recommends S3 for weights as well: mount them read-only at /models instead and this COPY can be dropped.)
COPY models/ /models/
COPY run.sh /app/run.sh
RUN chmod +x /app/run.sh
# The prebuilt indexes (dbgap.sqlite, pubmed.sqlite, vocab.sqlite, build_report.json) are deliberately NOT copied: pubmed.sqlite
# is far too large for an image layer (FAQ A4.10 / A4.15). Mount the index folder READ-ONLY at /index at run time:
#   docker run --network none -v <index>:/index:ro -v <data>:/data:ro -v <out>:/out <image> --task 100
# run.sh never builds an index: a missing file stops the run with an error naming the fix (README_INDEX.md).
VOLUME ["/index"]
ENTRYPOINT ["/app/run.sh"]
