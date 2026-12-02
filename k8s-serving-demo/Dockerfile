FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir flask numpy scikit-learn
COPY app.py .
EXPOSE 5001
CMD ["python", "app.py"]
