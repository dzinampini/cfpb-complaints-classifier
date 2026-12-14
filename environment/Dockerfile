FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /workspace

# Install minimal system runtime libraries needed by scientific Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Python dependencies first for optimal Docker layer caching
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt

# Copy inputs from least-frequently to most-frequently modified so large data
# layers stay cached when iterating on run configs or training code
COPY inputs/data/ /workspace/data/
COPY inputs/runs/ /workspace/runs/
COPY inputs/code/ /workspace/code/

CMD ["bash"]
