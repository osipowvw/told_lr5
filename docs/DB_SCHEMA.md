# Проектирование нереляционной БД

СУБД: MongoDB. База данных: `tobd_km5_variant_21`.

## Коллекция `raw_posts`

Исходные документы, полученные из открытого REST API.

| Атрибут | Тип | Описание |
|---|---:|---|
| `source` | string | Источник данных: `api` или `fallback` |
| `source_id` | int | Идентификатор записи во внешнем источнике |
| `source_url` | string | Ссылка на исходную запись или локальный источник |
| `title` | string | Заголовок документа |
| `body` | string | Текст документа |
| `tags` | array[string] | Теги исходной записи |
| `user_id` | int/null | Идентификатор пользователя из API |
| `reactions` | object/null | Реакции из API |
| `views` | int/null | Просмотры из API |
| `loaded_at` | string | Время загрузки в формате ISO |

Индекс: уникальный составной индекс `source + source_id`.

## Коллекция `documents`

Документы после чистки, нормирования, разбиения A/B и кластеризации.

| Атрибут | Тип | Описание |
|---|---:|---|
| `source_id` | int | Идентификатор исходной записи |
| `raw_text` | string | Объединение заголовка и тела |
| `clean_text` | string | Нормализованный текст без стоп-слов, цифр и пунктуации |
| `label` | string | Класс для классификации; берется из первого тега API |
| `split_flag` | string | `A_train_75` или `B_test_25` |
| `cluster` | int | Номер кластера KMeans |
| `processed_at` | string | Время обработки |

Индексы: `source_id`, `split_flag + label`.

## Коллекция `feature_vectors`

Сокращенное хранение характеристических векторов. Полный TF-IDF вектор является разреженным, поэтому в БД сохраняются наиболее значимые признаки документа.

| Атрибут | Тип | Описание |
|---|---:|---|
| `source_id` | int | Идентификатор документа |
| `label` | string | Истинный класс |
| `split_flag` | string | Флаг A/B выборки |
| `cluster` | int | Кластер |
| `top_tfidf_features` | object | До 20 признаков TF-IDF вида `слово: вес` |
| `created_at` | string | Время создания вектора |

## Коллекция `metrics`

Итоговые метрики и ссылки на визуализации.

| Атрибут | Тип | Описание |
|---|---:|---|
| `journal_number` | int | Номер в журнале |
| `source_variant` | string | Использованный источник |
| `classifier_variant` | string | Метод классификации |
| `documents_total` | int | Количество документов после фильтрации |
| `train_total` | int | Количество документов в A-выборке |
| `test_total` | int | Количество документов в B-выборке |
| `metrics_before_optimization` | object | Метрики базовой модели |
| `metrics_after_optimization` | object | Метрики оптимизированной модели |
| `visualizations` | object | Пути к PNG-файлам |
| `created_at` | string | Время расчета |
