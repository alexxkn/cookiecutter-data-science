# Credit Card Default Prediction API

## Описание проекта

Проект реализует production-like ML-сервис для прогнозирования дефолта клиента по кредитной карте

Цель проекта — пройти полный цикл внедрения модели машинного обучения:

- обучение модели бинарной классификации с учителем
- сохранение модели в файл
- загрузка модели для инференса
- реализация REST API на Flask
- контейнеризация сервиса через Docker
- публикация Docker-образа в Docker Hub
- описание архитектуры, логирования, мониторинга и A/B-тестирования

## Датасет

Используется датасет `UCI_Credit_Card.csv`

Целевая переменная: `default.payment.next.month`


Задача модели — предсказать вероятность дефолта клиента в следующем месяце

## Используемая модель

Модель обучается внутри `sklearn.pipeline.Pipeline`, который включает:
* StandardScaler
* LogisticRegression

Перед `LogisticRegression` используется `StandardScaler`, потому что признаки в датасете имеют разные масштабы.

Модель сохранена в файл `models/model_v1.pkl`

Файл модели содержит:
- обученную модель
- список признаков
- версию модели

## Структура проекта

```text
credit-card-ml-deployment/
├── app/
│   ├── __init__.py
│   ├── api.py
│   └── model_handler.py
├── docs/
│   ├── ab_test_plan.md
│   └── ARCHITECTURE.md
├── models/
│   ├── model_v1.pkl
│   ├── train_model.py
│   └── UCI_Credit_Card.csv
├── tests/
│   └── test_api.py
├── docker-compose.yml
├── Dockerfile
├── README.md
└── requirements.txt
```

Дополнительная документация вынесена в папку `docs/`:
- [`docs/ab_test_plan.md`](docs/ab_test_plan.md) — план A/B-тестирования двух версий модели
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — описание архитектурного подхода, логирования, мониторинга и возможного использования RabbitMQ

## Локальный запуск

### 1. Создать виртуальное окружение

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Установить зависимости

```bash
pip install -r requirements.txt
```

### 3. Обучить модель

```bash
python models/train_model.py
```

После выполнения появится файл:

```text
models/model_v1.pkl
```

### 4. Запустить Flask API

```bash
python app/api.py
```

Сервис будет доступен по адресу:

```text
http://localhost:5000
```

## Запуск тестов

```bash
pytest tests/test_api.py
```

Ожидаемый результат:

```text
3 passed
```

## Docker

### Сборка образа

```bash
docker build -t credit-card-default-api:v1 .
```

### Запуск контейнера

```bash
docker run --rm -p 5000:5000 credit-card-default-api:v1
```

## Docker Hub

Публичный Docker-образ: `alexxkn/credit-card-default-api:v1`

Запуск опубликованного образа:

```bash
docker run --rm -p 5000:5000 alexxkn/credit-card-default-api:v1
```

## Docker Compose

Запуск через Docker Compose:

```bash
docker compose up --build -d
```

Остановка:

```bash
docker compose down
```

## API

### GET /health

Проверка работоспособности сервиса

Пример запроса:

```bash
curl http://localhost:5000/health
```

Пример ответа:

```json
{
  "model_version": "v1",
  "status": "healthy"
}
```

### POST /predict

Получение прогноза дефолта

Пример запроса:

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 20000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 24,
    "PAY_0": 2,
    "PAY_2": 2,
    "PAY_3": -1,
    "PAY_4": -1,
    "PAY_5": -2,
    "PAY_6": -2,
    "BILL_AMT1": 3913,
    "BILL_AMT2": 3102,
    "BILL_AMT3": 689,
    "BILL_AMT4": 0,
    "BILL_AMT5": 0,
    "BILL_AMT6": 0,
    "PAY_AMT1": 0,
    "PAY_AMT2": 689,
    "PAY_AMT3": 0,
    "PAY_AMT4": 0,
    "PAY_AMT5": 0,
    "PAY_AMT6": 0
  }'
```

Пример ответа:
```json
{
  "model_version": "v1",
  "prediction": 1,
  "probability": 0.7754788294950142
}
```

Где:
- `prediction` — прогноз класса
  - `0` — дефолт не ожидается
  - `1` — дефолт ожидается
- `probability` — вероятность дефолта
- `model_version` — версия модели

## Формат входных данных

Сервис ожидает JSON-объект со всеми признаками клиента:

```text
LIMIT_BAL
SEX
EDUCATION
MARRIAGE
AGE
PAY_0
PAY_2
PAY_3
PAY_4
PAY_5
PAY_6
BILL_AMT1
BILL_AMT2
BILL_AMT3
BILL_AMT4
BILL_AMT5
BILL_AMT6
PAY_AMT1
PAY_AMT2
PAY_AMT3
PAY_AMT4
PAY_AMT5
PAY_AMT6
```

Если один или несколько признаков отсутствуют, API возвращает ошибку `400`

## Логирование

Сервис логирует обращения к `/predict` в JSON-формате в stdout

Пример лог-записи:

```json
{
  "timestamp": "2026-05-04T12:00:00+00:00",
  "endpoint": "/predict",
  "status": "success",
  "model_version": "v1",
  "prediction": 1,
  "probability": 0.7754788294950142
}
```

В production-среде такие логи могут собираться через ELK Stack, Grafana Loki или другой централизованный инструмент логирования

## ONNX-ML

Модель, обученную в scikit-learn, можно дополнительно преобразовать в формат ONNX-ML.

ONNX-ML нужен для переноса модели в универсальный формат, который можно запускать не только в Python, но и через ONNX Runtime.

Это может быть полезно для ускорения инференса, унификации формата модели и упрощения деплоя в разных средах.

Для конвертации sklearn-модели обычно используются библиотеки `skl2onnx` и `onnxruntime`.

## uWSGI + NGINX

В текущем учебном проекте Flask запускается встроенным сервером разработки

В production-среде обычно используется связка: NGINX + uWSGI + Flask application

Роли компонентов:

- `NGINX` принимает внешние HTTP-запросы, работает как reverse proxy, может обслуживать TLS, лимиты, таймауты и статические файлы
- `uWSGI` запускает Python-приложение как production-ready application server
- `Flask` содержит бизнес-логику API и инференс модели

## DVC и MLflow

`DVC` может использоваться для версионирования датасетов, обучающих выборок и артефактов модели

`MLflow` может использоваться для отслеживания экспериментов:

- параметры модели
- метрики
- версии моделей
- артефакты обучения

## Бизнес-метрики

Помимо технических ML-метрик, для банка важны бизнес-метрики

### 1. Снижение ожидаемых финансовых потерь

Можно оценивать сумму предотвращённых потерь за счёт выявления клиентов с высоким риском дефолта

Примерная логика расчёта:

```text
expected_loss = probability_of_default * credit_limit * loss_given_default
```

- `probability_of_default` — вероятность дефолта, которую возвращает модель
- `credit_limit` — кредитный лимит клиента
- `loss_given_default` — доля задолженности, которую банк потеряет при дефолте после взыскания и возвратов

Например, если модель оценила вероятность дефолта в `0.3`, кредитный лимит клиента равен `100 000`, а ожидаемая доля потерь при дефолте равна `0.6`, то ожидаемый риск потерь по клиенту составляет `18 000` денежных единиц
```text
expected_loss = 0.3 * 100000 * 0.6 = 18000
```

### 2. Доля одобренных заявок при контролируемом уровне риска

Модель должна не только снижать дефолты, но и не блокировать хороших клиентов

Метрика может считаться как:

```text
approval_rate = approved_applications / total_applications
```
Где:

- `approved_applications` — количество заявок, которые банк одобрил после скоринга
- `total_applications` — общее количество рассмотренных заявок

Например, если банк рассмотрел `10 000` заявок и одобрил `6 500`, то доля одобренных заявок составляет 65%

```text
approval_rate = 6500 / 10000 = 0.65
```
