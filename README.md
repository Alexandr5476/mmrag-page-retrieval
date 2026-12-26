# Поиск страниц по OCR

Сравнение трёх способов поиска внутри известного документа. Для каждого вопроса сохраняем до пяти номеров страниц в порядке убывания релевантности. Метрики и измерения лежат рядом с предсказаниями в `results/<имя опыта>/`.

## Материалы

Лучший результат на test получил Qwen3-Reranker-4B (без embedding модели). В попытке № 55 Recall@5 составил 86,50%. В репозитории доступны [итоговая выдача](results/qwen/test.jsonl), [ответ сервера](results/qwen/receipt.txt), [отчёт](REPORT.md) и [промпты](promts.md).

## Подготовка

Метрики и разбор ошибок приведены в [отчёте](REPORT.md).

Для запуска на Python 3.12 выполните необходимые команды для PowerShell из корня проекта.

```powershell
$env:MMRAG_HOME = 'D:\mmrag-local'
$env:HF_HOME = "$env:MMRAG_HOME\hf"
python -m venv "$env:MMRAG_HOME\venv"
& "$env:MMRAG_HOME\venv\Scripts\Activate.ps1"
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python prepare.py --models BAAI qfiles
```

Linux: задайть `export MMRAG_HOME="$HOME/mmrag-local"`, создайть окружение через `python3.12 -m venv "$MMRAG_HOME/venv"` и активировать его командой `source "$MMRAG_HOME/venv/bin/activate"` (остально не меняется). Переменную MMRAG_HOME задавайте в каждой новой сессии. По умолчанию используется .cache в корне проекта.

[Репозиторий](https://github.com/spbuiinod2026/MMRagChallenge) - источник данных MMDocIR и модулей baseline, challenge, evaluate и submit. `prepare.py` проверяет SHA-256 файлов курса. Для двух опытов с BGE достаточно `python prepare.py --models BAAI`.

## Запуск BGE

Каждая команда запускает отдельный процесс. Одна конфигурация перезаписывает только свои файлы. Модели читаются с диска, вычисления идут на одном GPU. Тесты в test_windows.py проверяют границы окон, восстановление последовательности токенов и выбор уникальных страниц при равенстве оценок.

```powershell
python run.py baseline lengths
python run.py baseline index
python run.py baseline dev
python run.py baseline test
python test_windows.py
python run.py chunks index
python run.py chunks dev
python run.py chunks test
```

## Проверка и отправка

Каждый запуск поиска вызывает оценщик курса. Чтобы перепроверить готовые файлы без GPU, выполните `python run.py baseline check`. Для второй конфигурации замените baseline на chunks, для третьей на qwen.

`python submit_run.py baseline` запускает локальную проверку submit.py. Для отправки в корне проекта нужен файл .env с переменными CHALLENGE_URL, CHALLENGE_KEY, STUDENT_FULL_NAME и STUDENT_GROUP. Передача на сервер происходит по команде `python submit_run.py baseline --send`. Скрипт проверяет формат ещё раз и сохраняет ответ в receipt.txt. История доступна по команде `python submit_run.py baseline --history`.

## Полный перебор с Qwen

```powershell
python run.py qwen benchmark
python run.py qwen dev
python run.py qwen test
python submit_run.py qwen
```

Первая команда измеряет время и память для нескольких размеров батча на dev. Она не меняет конфигурацию. Для повторения итогового прогона её можно пропустить. Векторный индекс не нужен. Используются веса Qwen в FP16, токенизатор BGE для границ фрагментов и стандартный SDPA PyTorch без обязательного FlashAttention, BF16 и квантизации. В каждом батче собраны пары близкой длины для одного вопроса. Верхний предел размера задаёт batch. Дополнительно ограничиваются число позиций после дополнения слева и произведение размера батча на квадрат длины самой длинной пары, чтобы ограничить память при обычной реализации внимания.