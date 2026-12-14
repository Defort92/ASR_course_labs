# Лабораторная №5. Краткая памятка

Основное [задание](LAB_05_DESCRIPTION.md) требует сравнить три системы на полном `test` набора `google/fleurs` для `ru_ru` и `en_us`.

| Система | Чекпойнт |
|---|---|
| Whisper | `large-v3-turbo` |
| Nemotron | `nvidia/nemotron-3.5-asr-streaming-0.6b` |
| GigaAM | `ai-sage/GigaAM-v4`, ветка `rnnt` |

Перед загрузкой ознакомьтесь с условиями в [RUN.md](RUN.md). Для прямого вызова `run_lab_05.py run` нужны оба флага `--allow-download --acknowledge-model-terms`.

Сохраните манифесты, `predictions.jsonl`, `predictions_metrics.jsonl`, окружение и две таблицы с WER, CER и RTF. Прослушайте по пять записей с наибольшим WER одной модели без пустых ответов и сопоставьте все три гипотезы с эталоном. В кратком шаблоне упомянуты два примера, но в основном задании требуется пять на язык.
