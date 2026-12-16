FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY ecg_service.py .
COPY model/ model/

RUN useradd --create-home app
USER app

EXPOSE 8000
CMD ["uvicorn", "ecg_service:app", "--host", "0.0.0.0", "--port", "8000"]
