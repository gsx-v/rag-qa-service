FROM python:3.12-slim

WORKDIR /app

# 禁止写 pyc、日志直出（不缓冲）——容器里看日志必须实时
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# chromadb 依赖的 onnxruntime 在 Linux 上需要 libgomp 运行库
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 先拷依赖清单再装依赖——利用 layer 缓存：改代码不会触发重装依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

COPY . .

EXPOSE 8000

# 容器级健康检查：编排系统自动探活，配合 /health 接口
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
