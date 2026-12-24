# Explainable Moderation of Russian-Language Comments

Ноутбуки для модерации русскоязычных комментариев. Модели определяют токсичность, выделяют фрагменты исходного текста и присваивают им типы. Для предсказанных фрагментов сохраняются цитата и символьный интервал `[start, end)`.

## Структура репозитория

```text
toxic_span_ru_comments_itmo_nlp/
├── README.md
├── .gitignore
├── LICENSE
├── requirements.txt
├── data/
│   ├── raw/
│   │   ├── labeled.csv
│   │   ├── data.ipynb
│   │   └── raw_data_splits/
│   │       ├── train_part_*.csv
│   │       ├── validation_part_*.csv
│   │       └── test.csv
│   └── annotated/
│       ├── dataset_final_corrected.csv
│       ├── validation_data_reviewed_corrected.csv
│       └── test_data_reviewed.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_tfidf_final.ipynb
│   ├── 03_rubert_final.ipynb
│   ├── 04_qwen_final.ipynb
│   └── 05_test_comparison.ipynb
├── artifacts/
│   ├── tfidf_files/
│   ├── rubert_files/
│   └── qwen3_final_results/
└── report/
    ├── final_report.pdf
    └── report_tex/
```

## Установка зависимостей

Из корня репозитория, для Python 3.11 или 3.12 на macOS и Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Этого окружения достаточно для TF-IDF и пересчёта тестовых метрик. Для EDA дополнительно установите зависимости визуализации в то же окружение:

```bash
python -m pip install matplotlib seaborn
```

## Данные

Источник — [Russian Language Toxic Comments на Kaggle](https://www.kaggle.com/datasets/blackmoon/russian-language-toxic-comments). Исходный CSV и готовое разбиение находятся в `data/raw/`. Для запуска с этими файлами скачивать датасет с Kaggle повторно не нужно.

| Файл | Назначение |
| --- | --- |
| [dataset_final_corrected.csv](data/annotated/dataset_final_corrected.csv) | Train с пересмотренной токсичностью, типами и цитатами |
| [validation_data_reviewed_corrected.csv](data/annotated/validation_data_reviewed_corrected.csv) | Validation с ручной разметкой |
| [test.csv](data/raw/raw_data_splits/test.csv) | Исходный тест Kaggle с бинарной меткой |
| [test_data_reviewed.csv](data/annotated/test_data_reviewed.csv) | Тот же тест с пересмотренными бинарными метками, типами и цитатами |

`toxic` — исходная метка Kaggle, `reviewed_toxic_label` — пересмотренная метка. `toxic_class` принимает значения `insult`, `profanity`, `identity_attack` и `threat`. У нейтрального комментария тип `normal` и пустое поле `toxic_phrase`. Строки одного комментария объединяются по `comment_id`. Несколько цитат одного типа разделены `;`. Исходный текст `comment` используется для восстановления и проверки границ.

## Запуск ноутбуков

| Ноутбук | Назначение | Окружение |
| --- | --- | --- |
| [01_eda.ipynb](notebooks/01_eda.ipynb) | Анализ корпуса, разбиения, типов и фрагментов | Локально |
| [02_tfidf_final.ipynb](notebooks/02_tfidf_final.ipynb) | Каскад TF-IDF + Logistic Regression для токсичности, границ и типов | Локально, CPU |
| [03_rubert_final.ipynb](notebooks/03_rubert_final.ipynb) | RuBERT с тремя головами для токсичности, BIO-разметки и типа фрагмента | Kaggle GPU или локальное окружение с GPU |
| [04_qwen_final.ipynb](notebooks/04_qwen_final.ipynb) | Qwen3-0.6B с LoRA. Финальный каскад `indexed_recovered` генерирует индексы границ | Kaggle, GPU T4 |
| [05_test_comparison.ipynb](notebooks/05_test_comparison.ipynb) | Сравнение сохранённых тестовых предсказаний трёх моделей | Локально, CPU |

В EDA задайте `annotated_dir = root / "data" / "annotated"` в ячейке с путями к данным.

### TF-IDF и RuBERT

Ноутбуки ожидают входные CSV в одной папке. Из корня репозитория подготовьте временную папку с именами, которые распознают оба ноутбука. Если JupyterLab уже запущен, перезапустите его из этого терминала, чтобы ядро получило переменную окружения.

```bash
export TOXIC_DATA_DIR="$(mktemp -d)"
cp data/annotated/dataset_final_corrected.csv "$TOXIC_DATA_DIR/dataset_final.csv"
cp data/annotated/validation_data_reviewed_corrected.csv "$TOXIC_DATA_DIR/"
cp data/raw/raw_data_splits/test.csv "$TOXIC_DATA_DIR/"
python -m jupyterlab
```

В ячейке настроек выбранного ноутбука замените `DATA_DIR = None` и выполните все ячейки сверху вниз:

```python
import os

DATA_DIR = Path(os.environ["TOXIC_DATA_DIR"])
```

Для **RuBERT** при локальном запуске дополнительно установите PyTorch и Transformers:

```bash
python -m pip install "torch>=2.6" "transformers==4.57.3"
```

В Kaggle подключите временные CSV как Dataset, включите GPU и укажите `DATA_DIR` через фактический путь из `/kaggle/input/`. Если локальные базовые веса отсутствуют, RuBERT загружает `DeepPavlov/rubert-base-cased` из Hugging Face.

TF-IDF записывает `tfidf_artifacts/tfidf_test_predictions.csv` и `tfidf_artifacts/tfidf_logreg.joblib`. RuBERT записывает `rubert_three_heads/test_predictions.csv` и `rubert_three_heads/model.pt`. Пути отсчитываются от рабочей папки ядра.

### Qwen на Kaggle

1. Откройте `04_qwen_final.ipynb` в Kaggle, включите GPU T4 и Internet для установки библиотек и загрузки весов.
2. Подключите Dataset с файлами `dataset_final_corrected.csv`, `validation_data_reviewed_corrected.csv` и исходным `test.csv`. Ноутбук сверяет контрольные суммы этих файлов. Сохраните исходные имена и содержимое.
3. Выполните **Run All** в свежей сессии. Первая ячейка настраивает версии Transformers, PEFT и Accelerate. Если подключено несколько версий данных, укажите в `DATA_DIR` путь к Dataset с нужными CSV.
4. Финальные предсказания, метрики и адаптеры сохраняются в `/kaggle/working/qwen3_final_results.zip`.

## Сравнение моделей

Для повторения оценки откройте `05_test_comparison.ipynb` и выполните все ячейки. В первой ячейке укажите абсолютный путь к репозиторию в `REPO`, если он расположен вне пути по умолчанию. Ноутбук читает три сохранённых экспорта:

- TF-IDF — [tfidf_test_predictions.csv](artifacts/tfidf_files/tfidf_test_predictions.csv).
- RuBERT — [test_predictions.txt](artifacts/rubert_files/test_predictions.txt), CSV с расширением `.txt`.
- Qwen — [test_predictions.jsonl](artifacts/qwen3_final_results/test_predictions.jsonl).

Пересчёт работает на CPU без обучения и запуска моделей. Ноутбук проверяет совпадение ID и текстов с исходным тестом. Он считает F1 токсичного класса по обеим версиям бинарных меток, micro- и macro-F1 типов по комментариям и F1 точных пар «тип + цитата» в пределах одного `comment_id`.

Основной срез сравнения содержит **1 405 комментариев** после исключения 37 тестовых текстов, совпадающих с исходным train после нормализации регистра и пробелов. Ноутбук также выводит полный тест и контрольный срез из **1 402 комментариев**, где дополнительно исключены три совпадения с validation. Во всех срезах к предсказаниям моделей применяется один фильтр.

[Отчёт (PDF)](report/final_report.pdf).