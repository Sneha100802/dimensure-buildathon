FROM python:3.13-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DIMENSURE_AI_CACHE_DIR=/var/lib/dimensure/cache

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --uid 10001 --create-home dimensure \
    && install -d -o dimensure -g dimensure /var/lib/dimensure/cache

COPY app.py ./
COPY .streamlit/config.toml .streamlit/config.toml
COPY dimensure/ dimensure/
COPY config/rate_card.yaml config/couriers.yaml config/boxes.yaml config/
COPY data/catalogue.csv data/billing_alt_format.csv data/billing_alt_format_2.csv data/

USER 10001
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD ["python", "-c", "from urllib.request import urlopen; assert urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).status == 200"]

CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.fileWatcherType=none"]
