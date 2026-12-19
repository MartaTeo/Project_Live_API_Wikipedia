FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY kafka/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
COPY pilot_diff.py /app/pilot_diff.py
COPY kafka/pipeline.py kafka/replay.jsonl /app/kafka/
ENTRYPOINT ["python", "/app/kafka/pipeline.py"]
