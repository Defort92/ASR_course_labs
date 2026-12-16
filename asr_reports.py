"""Автономные отчёты ASR. Запуск из корня: python asr_reports.py."""
import base64
import csv
import json
import re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TITLES = ["От звука к признакам", "Устойчивость Whisper", "Витерби и языковая модель", "Как CTC выбирает текст",
          "Сравнение систем распознавания речи"]
STYLE = """
*{box-sizing:border-box}body{margin:auto;padding:4vw 5vw 8vw;max-width:1180px;background:#f3f6fa;color:#182f49;font:17px/1.55 'Segoe UI',sans-serif}
header,section,details,a{display:block;background:white;padding:22px 3%;margin:16px 0;border-radius:16px;box-shadow:0 3px 15px #153d630b;overflow:auto}
header{background:#153552;color:white}header b{color:#7fe3d2;letter-spacing:2px}
h1{font-size:clamp(28px,4vw,46px);margin:8px 0;line-height:1.2}h2{font-size:23px;margin:0 0 12px}
summary,a{cursor:pointer;font-weight:650;color:#066d68}a{text-decoration:none;font-size:21px}
summary:hover,a:hover{color:#b54a17}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:10px;text-align:left;border-bottom:1px solid #dfe8ef}th{color:#406079;background:#edf3f7}
tr:hover{background:#effaf7}img{display:block;width:100%;margin:15px auto}audio{width:100%;max-width:420px;display:block;margin:10px 0}
.bar{display:grid;grid-template-columns: minmax(130px,26%) 1fr 85px;align-items:center;margin:10px 0;gap:10px}
i{background:#13887f;height:16px;border-radius:4px}strong{color:#066d68}small{color:#526a80}
@media print{body{padding:0;font-size:12px}section,details{break-inside:avoid}audio{display:none}}
"""


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fmt(x, digits=3):
    return f"{float(x):.{digits}f}".replace(".", ",")


def pct(x):
    return fmt(float(x)*100, 2) + " %"


def table(headers, rows):
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def media(path):
    if not path.is_file():
        return ""
    mime = {".png":"image/png", ".svg":"image/svg+xml", ".wav":"audio/wav"}[path.suffix]
    src = f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()
    if path.suffix == ".wav":
        return f'<audio controls preload="none" src="{src}"></audio>'
    return f'<img loading="lazy" alt="{escape(path.stem)}" src="{src}">'


def section(title, content):
    return f"<section><h2>{escape(title)}</h2>{content}</section>"


def fold(title, content):
    return f"<details><summary>{escape(title)}</summary>{content}</details>"


def bars(pairs):
    peak = max([v for _, v in pairs] + [1e-12])
    return "".join(f'<div class="bar">{escape(k)}<i style="width:{v/peak*100}%"></i>{pct(v)}</div>' for k,v in pairs)


def audio_report(out, audio):
    rows = read(out/"audio_summary.csv")
    data = [(r["filename"].replace("_speech_like.wav",""), fmt(r["duration_s"]), fmt(r["peak_amplitude"]),
             fmt(r["rms"]), pct(r["silence_fraction"]), fmt(100*float(r["clipping_fraction"]),4)) for r in rows]
    body = section("Сравнение записей", table(["Вариант","Секунды","Пик","RMS","Тишина","У пика, %"],data)
                   + "<p>Сравните RMS и долю отсчётов у пика. Плоские вершины на увеличенной осциллограмме помогают отличить клиппинг от обычного громкого звука.</p>")
    body += section("Форма волны и энергия в мел-полосах", media(out/"feature_comparison_contact_sheet.png"))
    for r in rows:
        path = Path(r["filename"])
        plots = [("Участок волны","waveform_zoom"),("Частоты во времени","stft_spectrogram"),("Мел-полосы","log_mel"),("Коэффициенты MFCC","mfcc")]
        body += fold(path.name, media(audio/path.name) + "".join(f"<h3>{label}</h3>"+media(out/f"{path.stem}_{key}.png") for label,key in plots))
    return f"Записей в анализе — {len(rows)}. Раскройте название WAV под сводным графиком, чтобы послушать звук и изучить признаки.", body


def whisper(out, skip):
    plots = section("Чистая речь и шум 10 дБ",media(out/"figures/clean_vs_augmented.png"))
    plots += fold("SpecAugment · маски только на признаках",media(out/"figures/specaugment_feature_only.png"))
    if skip:
        return "Распознавание пропущено. Показаны только преобразования звука и признаков.", plots
    rows = sorted(read(out/"results/aggregate_results.csv"),key=lambda r:float(r["mean_wer"]))
    items = read(out/"results/per_item_results.csv")
    body = section("Средняя ошибка по словам (WER)", bars([(r["condition"],float(r["mean_wer"])) for r in rows])+
                   "<p>Меньше — лучше. WER учитывает замены, удаления и вставки слов. Из-за вставок результат может превышать 100 %.</p>")
    body += section("Качество и скорость",table(["Условие","Фраз","WER","CER","RTF"],
        [(r["condition"],r["utterance_count"],pct(r["mean_wer"]),pct(r["mean_cer"]),fmt(r["mean_rtf"],4)) for r in rows])+
        "<p>CER показывает ошибки по символам. RTF — суммарное время распознавания, делённое на длительность аудио. При RTF ниже 1 обработка быстрее воспроизведения.</p>")
    body += "<h2>Послушайте фразу и сравните расшифровки</h2>"
    for key in dict.fromkeys(r["item_id"] for r in items):
        group = [r for r in items if r["item_id"]==key]
        content = "<p>Эталон · "+escape(group[0]["reference_raw"])+"</p>"
        for r in group:
            cond = r["condition"]
            content += f'<strong>{escape(cond)} · WER {pct(r["wer"])}</strong><br>{escape(r["hypothesis_raw"])}'
            content += media(out/"augmented"/Path(f"{key}__{cond}.wav").name)+"<hr>"
        body += fold(key, content)
    return f'{len(items)} записей. Самый высокий WER в условии {rows[-1]["condition"]} — {pct(rows[-1]["mean_wer"])}.', body+plots


def alignment(out):
    path = read(out/"alignment_path.csv")
    scores = read(out/"candidate_scores.csv")
    body = section("Лучший путь по кадрам",media(out/"viterbi_trellis.svg")+
        table(["Кадр","Состояние","Цена кадра","Накоплено"],[(r["frame"],r["state_label"],fmt(r["emission_cost"]),fmt(r["path_cost_so_far"])) for r in path]))
    body += section("Как вес языка меняет выбор фразы","<p>Итог = акустическая оценка + λ × языковая оценка. Побеждает наибольшая сумма. Здесь сравниваем отдельный набор готовых фраз.</p>"+
        table(["Вес λ","Победитель","Итог"],[(fmt(r["lm_weight"],2),r["transcript"],fmt(r["combined_log_score"],4)) for r in scores if r["rank"]=="1"]))
    body += fold("Все оценки кандидатов",table(["λ","Место","Фраза","Акустика","Язык","Итог"],
        [(r["lm_weight"],r["rank"],r["transcript"],fmt(r["acoustic_log_score"]),fmt(r["lm_log_score"]),fmt(r["combined_log_score"])) for r in scores]))
    return " → ".join(r["state_label"] for r in path)+" · Стоимость пути "+fmt(path[-1]["path_cost_so_far"]),body


def ctc(out):
    s = json.loads((out/"summary.json").read_text(encoding="utf8"))
    paths = read(out/"paths.csv")
    matches = [r for r in paths if r["transcript"]==s["target"]]
    cells = s["final_alpha_cells"]
    body = section("Какие пути дают строку «"+s["target"]+"»",table(["Путь по кадрам","Вероятность"],
        [(" → ".join(json.loads(r["path"])),fmt(r["probability"],5)) for r in matches])+
        "<p>Сначала объединяем соседние повторы, потом убираем blank. Сумма вероятностей подходящих путей — <strong>"+fmt(sum(float(r["probability"]) for r in matches),5)+"</strong>.</p>")
    body += section("Проверка прямым алгоритмом",media(out/"forward_table.svg")+"Сумма конечных ячеек · "+" + ".join(fmt(x,5) for x in cells)+" = "+fmt(sum(cells),5))
    body += section("Декодирование на другом примере",f'<p>Жадный выбор · {escape(" → ".join(s["greedy_path"]))} → <strong>{escape(s["greedy_transcript"])}</strong></p>'
        +f'<p>Поиск по префиксам с шириной {s["beam_width"]} объединяет пути к одной строке. Лидер — <strong>{escape(s["beam_best"])}</strong>.</p>'
        +bars([(k or "∅",v) for k,v in s["beam_ledger"]]))
    return f'Подходят {len(matches)} из {len(paths)} путей. Вероятность строки «{s["target"]}» равна {fmt(s["transcript_probability"],5)}.',body


def comparison(out):
    """Render the sections and tables used by lab 05's REPORT.md."""
    source = (out.parent / "REPORT.md").read_text(encoding="utf8")
    body = """<style>
    section a{display:inline;padding:0;margin:0;font-size:inherit;box-shadow:none}
    section{overflow-wrap:anywhere}table{white-space:normal;font-size:15px}
    td,th{vertical-align:top}td:first-child{min-width:100px}
    .scroll{overflow:auto}.scroll table{min-width:640px}
    .wide table{min-width:1040px}.wide td:first-child{width:18%}
    h3{border-top:1px solid #dfe8ef;padding-top:20px}
    </style>"""
    for part in re.split(r"^## ", source, flags=re.M)[1:]:
        title, text = part.split("\n", 1)
        content = ""
        for block in re.split(r"\n\s*\n", text.strip()):
            if block.startswith("<!--"):
                continue
            if block.startswith("### "):
                lang = block[4:6]
                index = int(block.rsplit(":", 1)[1])
                wav = out / f"whisper_{lang}" / f"test_{index}.wav"
                if not wav.is_file():
                    raise FileNotFoundError(wav)
                content += f"<h3>{escape(block[4:])}</h3>" + media(wav)
            elif block.startswith("|"):
                rows = [[v.strip().strip("`") for v in line.strip("|").split("|")]
                        for line in block.splitlines()]
                css = "scroll wide" if len(rows[0]) > 5 else "scroll"
                content += f'<div class="{css}">' + table(rows[0], rows[2:]) + "</div>"
            else:
                html = escape(block).replace(r"\(\sum_i D_i / \sum_i N_i\)", "Σ Dᵢ / Σ Nᵢ")
                html = html.replace(r"\(", "").replace(r"\)", "").replace("D_i", "Dᵢ").replace("N_i", "Nᵢ")
                html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html)
                html = re.sub(r"`([^`]+)`", r"<code>\1</code>", html)
                html = re.sub(r"\[(.+?)\]\((https://[^)]+)\)", r'<a href="\2">\1</a>', html)
                html = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", html)
                if html.startswith("- "):
                    content += "<ul>" + "".join(f"<li>{line[2:]}</li>" for line in html.splitlines()) + "</ul>"
                else:
                    content += f"<p>{html}</p>"
        body += section(title, content)
    return "Whisper, Nemotron и GigaAM на русской и английской речи · Google FLEURS", body


def page(title, label, lead, content):
    return (f'<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{escape(title)}</title><style>{STYLE}</style><body><header><b>{label}</b><h1>{escape(title)}</h1>'
            f'{escape(lead)}</header>{content}</body></html>')


def write_report(number, out, audio=None, skip=False):
    generators = [lambda: audio_report(out,audio),lambda: whisper(out,skip),lambda: alignment(out),lambda: ctc(out),
                  lambda: comparison(out)]
    lead, body = generators[number-1]()
    path = out/("features.html" if skip else "report.html")
    path.write_text(page(TITLES[number-1],f"ASR / 0{number}",lead,body),encoding="utf8")
    print("HTML:",path.resolve())


def write_index():
    links = ""
    for i,title in enumerate(TITLES,1):
        lab = ROOT/f"lab_0{i}_ru"
        links += f'<a href="{lab.name}/outputs/report.html">0{i}　 {title} →</a>'
    (ROOT/"Reports.html").write_text(page("Распознавание речи",f"ASR / 01–{len(TITLES):02d}","Результаты лабораторных работ",links),encoding="utf8")


if __name__ == "__main__":
    for i in range(1, len(TITLES)+1):
        lab = ROOT/f"lab_0{i}_ru"
        write_report(i,lab/"outputs",lab/"data/wav")
    write_index()

