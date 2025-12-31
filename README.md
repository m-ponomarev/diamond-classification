# diamond-classification

Постановка задачи:
На основе изображения алмаза необходимо определить его форму

Формат входных и выходных данных:
Входные данные: изображение алмаза (jpg файл)
Выходные данные: текст с названием формы алмаза

Метрики:
Используемые метрики качества: Accuracy и F1-score
Ожидаемые показатели: Accurcy > 0.8, F1-score > 0.8

Валидация и тест:
Датасет будет разделен на обучающую и тестовую выборки в отношении 90/10

Датасеты:
Источник данных: https://www.kaggle.com/datasets/aayushpurswani/diamond-images-dataset/data
Описание данных: данные содержат 48765 изображений алмазов 8 различных форм

## Setup

**Клонирование репозитория:**

```bash
git clone https://github.com/m-ponomarev/diamond-classification.git
cd diamond-classification
```

**Установка зависимостей**

```bash
uv sync
pre-commit install
```

**Запуск pre-commit**

```bash
pre-commit run -a
```

## Загрузка данных

Для загрузки набора данных можно воспользоваться скриптом download_data. Данные будут загружены в папку data

```bash
uv run diamond_classification/data/download_data.py
```

## Обучние модели

Для запуска обучения воспользуйтесь скриптом train.py

```bash
uv run diamond_classification/train.py
```

Чекпоинты моделей сохраняются в папку models

## Инференс

Для запуска инфереса воспользуйтесь командой:

```bash
uv run diamond_classification/infer.py "model_type" "weight_path" "image_path"
```

Пример:

```bash
uv run diamond_classification/infer.py cnn models/cnn/model_val_loss=0.00.ckpt data/round/111000-7014.jpg
```
