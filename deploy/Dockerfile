# Runtime for the pipeline. The code is bind-mounted read-only at /app and the data directories (cache, derived, dist,
# state) at /data, so the image holds only Python and the dependencies.
FROM python:3.14.7-slim

RUN pip install --no-cache-dir --root-user-action=ignore \
        pydantic==2.13.5 orjson==3.12.0 numpy==2.4.4 zstandard==0.25.0

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    AFFINEWATCH_HOME=/data
WORKDIR /app
ENTRYPOINT ["python3", "-m", "affinewatch"]
