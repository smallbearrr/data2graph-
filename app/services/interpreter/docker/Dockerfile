FROM docker.m.daocloud.io/library/python:3.10-slim

WORKDIR /workspace

# system deps for matplotlib + fonts (paper-friendly)
RUN apt-get update && apt-get install -y \
    build-essential \
    fontconfig \
    fonts-dejavu \
    && rm -rf /var/lib/apt/lists/*

# python deps
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -i https://mirrors.sustech.edu.cn/pypi/simple/ -r /tmp/requirements.txt

# Keep the container alive so CodeInterpreterTool can exec into it repeatedly.
CMD ["sh", "-lc", "while true; do sleep 3600; done"]
