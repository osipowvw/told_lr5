# TOBD KM-5 — кластеризация и классификация, вариант 21

Проект выполняет расчетное задание: получает текстовые документы из открытого API, очищает и нормирует данные, сохраняет их в MongoDB, формирует TF-IDF-векторы, выполняет кластеризацию KMeans и классификацию Random Forest с A/B-разбиением 75/25.

## Вариант

Номер в журнале: `21`.

- Источник данных: `(21 % 3) + 1 = 1` → открытое API.
- Метод классификации: `(21 % 4) + 1 = 2` → Random Forest.

В качестве открытого API используется DummyJSON Posts API: `https://dummyjson.com/posts`.

## Структура проекта

```text
.
├── data/
│   └── fallback_posts.json       # локальная выборка для запуска без сети
├── docs/
│   ├── DB_SCHEMA.md              # схема MongoDB
│   └── REPORT.md                 # описание выполнения задания
├── outputs/                      # сюда сохраняются метрики и графики
├── src/
│   ├── config.py                 # настройки варианта и окружения
│   ├── data_fetcher.py           # получение данных из API
│   ├── database.py               # MongoDB и JSON fallback-store
│   ├── main.py                   # CLI
│   ├── pipeline.py               # ML-пайплайн
│   ├── preprocessing.py          # чистка и нормирование текста
│   └── visualization.py          # построение графиков
├── tests/
├── docker-compose.yml            # MongoDB
├── requirements.txt
└── README.md
```

## Быстрый запуск

### 1. Создать виртуальное окружение

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

На Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Запустить MongoDB

```bash
docker compose up -d
```

MongoDB будет доступна на `mongodb://localhost:27017`.

### 3. Запустить полный pipeline

```bash
python -m src.main run --source api --storage mongo
```

Если API временно недоступен, приложение автоматически возьмет локальный набор `data/fallback_posts.json`. Для строгой проверки только через API используйте:

```bash
python -m src.main run --source api --storage mongo --strict-api
```

Для запуска без MongoDB можно использовать JSON-хранилище:

```bash
python -m src.main run --source fallback --storage json
```

## Проверка результата

После запуска должны появиться файлы:

```text
outputs/metrics_report.json
outputs/clusters_before.png
outputs/clusters_after.png
outputs/confusion_before.png
outputs/confusion_after.png
outputs/metrics_comparison.png
```

В MongoDB будут созданы коллекции:

```text
raw_posts
documents
feature_vectors
metrics
```

Проверить данные в MongoDB можно так:

```bash
docker exec -it tobd_km5_mongo mongosh
```

Затем в Mongo Shell:

```javascript
use tobd_km5_variant_21
db.raw_posts.countDocuments()
db.documents.countDocuments()
db.feature_vectors.findOne()
db.metrics.findOne()
```

В коллекции `documents` проверьте поле `split_flag`:

```javascript
db.documents.aggregate([
  { $group: { _id: "$split_flag", count: { $sum: 1 } } }
])
```

Ожидаемый результат: примерно 75% документов с флагом `A_train_75` и 25% с флагом `B_test_25`.

## Запуск тестов

```bash
pytest -q
```

Тесты используют локальный fallback-набор и JSON-хранилище, поэтому не требуют ни сети, ни MongoDB.

## Что реализовано по заданию

1. Использован вариант 1 источника данных — открытое API.
2. Выполнены чистка и нормирование текста.
3. Спроектирована нереляционная БД MongoDB.
4. Данные сохраняются в MongoDB.
5. Выполнено формирование TF-IDF-векторов.
6. Добавлен A/B-флаг: 75% обучение, 25% тест.
7. Использован метод Random Forest.
8. Рассчитаны precision, recall, F-мера и accuracy.
9. Сделана визуализация до и после оптимизации.
10. Добавлены выводы и предложение по повышению качества классификации.
