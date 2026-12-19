# MLflow tracking server + registry, backed by Postgres (metadata) and MinIO/S3 (artifacts)
FROM python:3.11-slim
RUN pip install --no-cache-dir mlflow==3.12.0 psycopg2-binary==2.9.10 boto3==1.40.0
EXPOSE 5000
