FROM python:3.11-slim
WORKDIR /app
COPY service.py .
ENV LAB_BIND=0.0.0.0 LAB_PORT=8080
USER 65534:65534
CMD ["python", "service.py"]
