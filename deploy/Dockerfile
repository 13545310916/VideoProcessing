FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir "pillow>=13.0.0,<14" "onnxruntime==1.19.2"

RUN if [ ! -f config.toml ]; then cp config.example.toml config.toml; fi

EXPOSE 8501 8080
CMD ["bash", "deploy/start.sh"]
