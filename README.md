# Поиск страниц по OCR

Сравнение трёх способов поиска внутри известного документа. Для каждого вопроса сохраняем до пяти номеров страниц в порядке убывания релевантности. Метрики и измерения лежат рядом с предсказаниями в `results/<имя опыта>/`.

## Подготовка

Нужны Python 3.12, одна видеокарта NVIDIA и драйвер с поддержкой CUDA 12.8. Команды для PowerShell из корня проекта.

```powershell
$env:MMRAG_HOME = 'D:\mmrag-local'
$env:HF_HOME = "$env:MMRAG_HOME\hf"
python -m venv "$env:MMRAG_HOME\venv"
& "$env:MMRAG_HOME\venv\Scripts\Activate.ps1"
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python prepare.py --models BAAI qfiles
```

В Linux задайте `export MMRAG_HOME="$HOME/mmrag-local"`, создайте окружение через `python3.12 -m venv "$MMRAG_HOME/venv"` и активируйте его командой `source "$MMRAG_HOME/venv/bin/activate"`. Команды установки через pip и подготовки данных те же. Переменную MMRAG_HOME задавайте в каждой новой сессии. По умолчанию используется .cache в корне проекта.

[Репозиторий курса](https://github.com/spbuiinod2026/MMRagChallenge) служит источником данных MMDocIR и модулей baseline, challenge, evaluate и submit. `prepare.py` проверяет SHA-256 файлов курса. Для двух опытов с BGE достаточно `python prepare.py --models BAAI`. Ревизии зафиксированы в config.json. Изображения не нужны.

## Запуск BGE

Каждая команда запускает отдельный процесс. Одна конфигурация перезаписывает только свои файлы. Модели читаются с диска, вычисления идут на одном GPU. Проверка корпуса в test_windows проверяет границы окон, восстановление последовательности токенов и выбор уникальных страниц при равенстве оценок.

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

`python submit_run.py baseline` запускает локальную проверку submit.py. Для отправки создайте в корне проекта файл .env с переменными CHALLENGE_URL, CHALLENGE_KEY, STUDENT_FULL_NAME и STUDENT_GROUP. Значения первых двух выдаёт преподаватель. Передача на сервер происходит только по явной команде `python submit_run.py baseline --send`. Скрипт проверяет формат ещё раз и сохраняет ответ в receipt.txt. История доступна по команде `python submit_run.py baseline --history`.
