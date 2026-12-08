# Сервис предсказания оттока (пример к главе 7.2)

Запуск локально (Python 3.10+):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py                      # обучение, CV ROC-AUC, model.joblib
pytest -q                            # контракт API и совпадение ответа с моделью
uvicorn app:app --port 8000          # документация API: http://localhost:8000/docs
```

Запрос:

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"tenure_months": 5, "monthly_fee": 42.5, "support_calls": 4, "tariff": "basic", "region": "north"}'
```

Docker: `docker build -t churn-api . && docker run -p 8000:8000 churn-api`.

Данные синтетические (генерируются в `train.py`), чтобы пример работал без скачиваний.
