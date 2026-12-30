FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/home/fortify
RUN useradd --create-home --uid 10001 fortify && mkdir /app/logs && chown fortify /app/logs
COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir "transformers>=4.40"
COPY main.py config.py classifier.py detection.py demo_ui.py stats.py stats_ui.py ./
USER fortify
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=90s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
