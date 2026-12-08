# Сборка: docker build -t churn-api .   Запуск: docker run -p 8000:8000 churn-api
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY train.py app.py ./
# модель обучается при сборке образа — образ воспроизводим и самодостаточен
RUN python train.py
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
