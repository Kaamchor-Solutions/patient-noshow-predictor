FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY noshow/ noshow/

# Train first and mount the artifacts, e.g.:
#   docker run -p 8000:8000 -v $(pwd)/artifacts:/app/artifacts noshow-radar
EXPOSE 8000
CMD ["uvicorn", "noshow.serve:app", "--host", "0.0.0.0", "--port", "8000"]
