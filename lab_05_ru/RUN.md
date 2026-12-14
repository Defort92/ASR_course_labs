# Запуск лабораторной №5 в Windows

Команды выполняются в PowerShell. Достаточно системного Python с pip, драйвера NVIDIA и доступного в PATH `ffmpeg`. Скрипт использует две отдельные среды Python 3.12. Активировать их вручную не нужно.

## 1. Установить зависимости

```powershell
Set-Location 'G:\ITMO\ASR_course_labs'
python lab_05_ru/scripts/lab05.py setup
```

Команда устанавливает пакеты в `.venv-asr-lab05-giga` и `.venv-asr-lab05-nemo`, при необходимости загружает uv и Python 3.12. Затем проверяет импорты, видимость GPU и FFmpeg. Веса и FLEURS на этом шаге не загружаются. Для установки и эксперимента нужны интернет и несколько гигабайт свободного места. Кэши сохраняются в `.cache` проекта.

После установки отдельно повторить проверку можно командой `python lab_05_ru/scripts/lab05.py check`.

## 2. Прочитать условия и запустить эксперимент

- [Whisper Large-v3 Turbo](https://huggingface.co/openai/whisper-large-v3-turbo) и [конвертация для CTranslate2](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo) распространяются по [MIT](https://opensource.org/license/mit).
- [Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) использует [OpenMDW 1.1](https://openmdw.ai/license/1-1/).
- [GigaAM-v4 RNNT](https://huggingface.co/ai-sage/GigaAM-v4/tree/rnnt) использует [MIT](https://huggingface.co/ai-sage/GigaAM-v4/blob/rnnt/LICENSE). Для загрузки через Transformers выполняется [код модели из фиксированной ревизии](https://huggingface.co/ai-sage/GigaAM-v4/blob/9fe3ebf50c9e0cce5eed60d546938632238b6a96/modeling_gigaam.py) с параметром `trust_remote_code=True`.
- Источник записей и условия использования указаны в [карточке Google FLEURS](https://huggingface.co/datasets/google/fleurs).

После принятия условий выполните одну команду.

```powershell
python lab_05_ru/scripts/lab05.py run --accept-terms
```

Флаг передаёт в исходную программу `--allow-download --acknowledge-model-terms`. Вручную искать файлы моделей и аудио не нужно. Скрипт последовательно запускает шесть отдельных процессов. Каждый работает с одним языком и одной моделью. Аудио и ответы обрабатываются локально.

| Среда | Модель | Настройки GPU | Каталоги внутри outputs |
|---|---|---|---|
| giga | Whisper | FP16, beam size 5 | `whisper_ru`, `whisper_en` |
| nemo | Nemotron | FP32, offline | `nemotron_ru`, `nemotron_en` |
| giga | GigaAM | энкодер FP16, RNNT raw | `gigaam_ru`, `gigaam_en` |

Русский test содержит 775 записей, английский 647. Ход обработки выводится каждые 25 примеров. После каждого примера сохраняется строка в `predictions.jsonl`. После завершения пары создаётся `predictions_metrics.jsonl`. Если остановили процесс, повторите ту же команду. При совпадении манифеста уже записанные примеры заново не распознаются. Если изменили параметры, сохраните старый каталог отдельно, чтобы не смешать измерения.

## 3. Прослушать записи и завершить отчёт

Успешная команда `run` сама собирает отчёт. Откройте страницу с десятью плеерами, эталонами, расшифровками и WER.

```powershell
Start-Process .\lab_05_ru\outputs\listen.html
```

В [REPORT.md](REPORT.md) заполните таблицу «Разбор после прослушивания» и выводы. Номера записей совпадают с номерами на странице. Для каждой укажите конкретное место расхождения и возможное объяснение. Например, если слышно одно и то же число, а в текстах оно записано словами и цифрами, это может быть эффектом нормализации. Не приписывайте ошибку фоновому шуму, если его не слышно.

Для повторной сборки из локальных файлов без сети и повторного запуска моделей достаточно следующей команды.

```powershell
python lab_05_ru/scripts/lab05.py report
```

Обновляется только блок между `<!-- BEGIN LAB05 -->` и `<!-- END LAB05 -->`. Заметки ниже остаются на месте. Для повторной сборки нужны заполненные каталоги всех шести прогонов, включая экспортированные WAV Whisper. При отсутствии WAV повторите шаг 2.

## 4. Проверить комплект для сдачи

- В [REPORT.md](REPORT.md) должны быть окружение, две таблицы по три модели, десять примеров с ID и результатами всех систем, собственные наблюдения и вывод.
- Сохраните локально по шесть `manifest.json`, `environment.json`, `predictions.jsonl` и `predictions_metrics.jsonl`, а также сводки в `outputs/tables/`. Файлы JSONL каждого русского запуска должны содержать по 775 строк, английского по 647.
- В Git включаются код, тесты, инструкции и заполненный отчёт. По [README](README.md) папка `outputs/`, кэши, набор данных, веса и виртуальные среды исключены. Если преподаватель запросит исходные измерения, передайте файлы результатов отдельно.

## Проверка кода без скачиваний

```powershell
python -X utf8 -m unittest discover -s lab_05_ru/tests -v
python -X utf8 lab_05_ru/scripts/run_lab_05.py preflight --language ru
python -X utf8 lab_05_ru/scripts/run_lab_05.py preflight --language en
```

Тесты с искусственными данными проверяют логику расчётов, сопоставление ID, продолжение и сборку отчёта. Получить реальные WER, CER и время инференса можно только на шаге 2.
