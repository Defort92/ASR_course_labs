# Запуск лабораторной №4

Нужен Python 3.10+; сторонние зависимости отсутствуют. Работа проверена с Python 3.13.5 в Windows.

Официальные тесты импортируют пакет `scripts` относительно каталога лабораторной, поэтому полный набор следует запускать из `lab_04_ru`.

Из корня репозитория в PowerShell:

```powershell
cd lab_04_ru
$env:PYTHONUTF8 = '1'
python -m unittest discover -s tests -v
python scripts/run_lab_04.py --output-dir outputs
```

Или без изменения текущего каталога:

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = "$PWD\lab_04_ru"
python -m unittest discover -s lab_04_ru/tests -v
python lab_04_ru/scripts/run_lab_04.py --output-dir lab_04_ru/outputs
```

Ожидается успешное выполнение 13 тестов. Runner не печатает сводку в терминал, но создаёт:

- `outputs/paths.csv`;
- `outputs/forward_table.csv`;
- `outputs/decoding.csv`;
- `outputs/summary.json`;
- `outputs/forward_table.svg`.

Ключевые ожидаемые значения:

```text
path_count = 27
matching_path_count = 5
P(ba|x) = 0.661
terminal alpha = [0.581, 0.080]
greedy = a
beam width 5 = ab
beam mass(ab) = 0.3115
```

`forward_table.svg` открывается обычным браузером. Полное объяснение вычислений и результатов находится в [REPORT.md](REPORT.md).

## Состав решения

- `scripts/ctc_core.py` — свёртка и агрегация путей;
- `scripts/ctc_forward.py` — прямой алгоритм CTC;
- `scripts/ctc_decode.py` — greedy и prefix beam search;
- `tests/` — официальные и дополнительные проверки;
- `data/` — фиксированные синтетические вероятности;
- `outputs/` — воспроизводимые результаты;
- `REPORT.md` — описание выполненной работы и ответы.
