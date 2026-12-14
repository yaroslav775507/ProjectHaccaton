"""Evaluate the frozen release once, without refitting on validation or test."""
import numpy as np
from threadpoolctl import threadpool_limits
from src.common import (C, LABELS, MAN, REPORT, ROOT, read_json, write_json, sha, utc, code_hash)
from src.data.prepare import load, make_split
from src.history import lagged
from src.metrics import summarize, temporal
from src.model import load_model
from src.predict import classify, rule, blend


def render(metrics):
    v = read_json(REPORT/"validation.json")
    ab = read_json(REPORT/"without-rd.json")
    results = metrics["results"]
    m = results["model"]
    days = metrics["days"]
    rows = []
    for key in ("majority","rule","unsmoothed","model"):
        x = results[key]
        q = x["temporal"]
        lag = q["mean_delay_min"]
        rows.append(f"| {key} | {v['results'][key]['macro_f1']:.4f} | {x['macro_f1']:.4f} | "
                    f"{x['accuracy']:.4f} | {q['mean_duration_min']:.2f} | {q['switches_per_1000']:.1f} | "
                    f"{q['false_per_1000']:.1f} | {q['missed_share']:.1%} | "
                    + (f"{lag:.2f}" if lag is not None else "—") + " |")
    text = f"""# Проверка направления рынка · 1m

Модель {metrics['model_version']}. Единица оценки — окно одного инструмента.
Более длинные ряды имеют больший вес. Соседние окна перекрываются.

## Разделение и исключения

| UTC | Строк | Прогрев | Нет будущего | Доступно | Использовано |
|---|---:|---:|---:|---:|---:|
"""
    for key,r in metrics["coverage"].items():
        text += (f"| {key} | {r['raw_rows']:,} | {r['warmup']:,} | {r['no_future']:,} | "
                 f"{r['eligible']:,} | {r['used']:,} |\n")
    text += f"""
Train 1–15 октября, validation 17–21, test 22–27. 16 октября нет данных.
В начале каждого участка исключены первые 63 позиции, в конце — последние 10 из оставшихся.
Защитный интервал не допускает общей свечи в разных выборках, включая горизонты меток.
На train взято каждое десятое окно со случайной начальной фазой (seed {C['seed']}) для экономии
памяти и сокращения перекрытия целей. Все доступные validation и test обработаны подряд.
Числа примеров train в порядке SELL_HOLD, NEUTRAL, BUY_HOLD равны {v['train_counts']}.
Фактические границы тестовых точек от {metrics['first']} до {metrics['last']}, UTC.

## Сравнение

| Вариант | F1 val | F1 test | Accuracy test | Длина, мин | Смен / 1000 | Ложных / 1000 | Пропуски | Задержка, мин |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(rows)
    text += f"""

F1 — среднее по трём классам с одинаковым весом. Majority всегда выбирает самый частый
класс train. Rule использует знак десятиминутной лог-доходности, умноженный на
{v['rule']['sign']}, если её модуль в единицах волатильности ≥ {v['rule']['threshold']},
иначе NEUTRAL. Делитель равен max(σ за 30 минут, 0.00001) × √10.
Знак и порог выбраны только на validation. Unsmoothed использует ту же политику без усреднения.

Длина — средняя длительность серии одного предсказания. Ложное переключение — один эпизод
A→B→A длиной B в 1–2 минуты при неизменной истинной метке. Знаменатель — 1000 смежных
минутных переходов одного инструмента. Задержка — время от начала истинной серии ±1 до первого
совпадения в её первых 10 барах (только найденные серии). Пропуски — доля серий без совпадения.
Серии на границах усечены. Задержка относится к ретроспективному началу, сама метка
становится известна лишь через 10 закрытий. Сглаживание уменьшает дрожание ценой пропусков.

## По классам на test

| Класс | Precision | Recall | F1 | Истинных | Предсказано |
|---|---:|---:|---:|---:|---:|
"""
    for key,r in m["per_class"].items():
        text += (f"| {key} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
                 f"{r['support']:,} | {r['predicted']:,} |\n")
    text += """
### Матрица ошибок

Строки обозначают истинный класс, столбцы — прогноз.

| Истина | SELL_HOLD | NEUTRAL | BUY_HOLD |
|---|---:|---:|---:|
"""
    for label,row in zip(LABELS,m["confusion_matrix"]):
        text += f"| {label} | " + " | ".join(f"{n:,}" for n in row)+" |\n"
    text += """
### Macro-F1 по дате последнего входного бара UTC

| Дата | Окон | Majority | Rule | Модель |
|---|---:|---:|---:|---:|
"""
    for day, r in days.items():
        text += (f"| {day} | {r['model']['n']:,} | {r['majority']['macro_f1']:.4f} | "
                 f"{r['rule']['macro_f1']:.4f} | {r['model']['macro_f1']:.4f} |\n")
    text += f"""
## Надёжность и ограничения

Средняя вероятность выбранного класса на test равна {metrics['mean_confidence']:.3f}.
Вероятности не калибровались. Частотная поправка меняет выбор класса, поэтому
выбранный класс не всегда соответствует максимуму исходных вероятностей.
Контрольный эксперимент без пяти признаков RD дал на validation macro-F1
{ab['fixed']['macro_f1']:.4f} с теми же порогами, {ab['tuned']['macro_f1']:.4f} после
отдельного выбора порогов против {v['results']['model']['macro_f1']:.4f} с RD.
Влияние RD велико. Из CSV нельзя доказать причинность внешнего расчёта RD или его
совпадение с онлайн-версией. Необходимо сверить расчёт на одинаковых timestamps.

Тест охватывает шесть дней одного месяца. Он не доказывает переносимость в другие
периоды или на новые инструменты. Высокая доля NEUTRAL делает accuracy недостаточной
для выбора модели. Разметка отражает формальное правило устойчивости. Доходность не оценивалась.
"""
    (REPORT/"evaluation.md").write_text(text)


def main():
    bundle, meta = load_model(ROOT)
    for name,digest in meta["hashes"].items():
        if sha(MAN/name) != digest:
            raise ValueError("training manifests changed")
    if meta["train_sha256"] != code_hash("src/train.py","src/metrics.py","src/history.py"):
        raise ValueError("training code changed")
    make_split("test")
    d = load("test")
    y = d["y"]
    history = lagged(d,bundle["model"],len(bundle["weights"]))
    p = blend(history,bundle["weights"])
    pred = dict(majority=np.full_like(y,bundle["majority"]),rule=rule(d["x"],**bundle["rule"]),
                unsmoothed=classify(history[0],bundle["prior"],**bundle["policy"]),
                model=classify(p,bundle["prior"],**bundle["policy"]))
    dates = d["t"].astype("datetime64[ms]").astype("datetime64[D]")
    results = {k:dict(**summarize(y,a),temporal=temporal(d,a)) for k,a in pred.items()}
    daily = {}
    for date in np.unique(dates):
        mask = dates == date
        daily[str(date)] = {k:summarize(y[mask],a[mask]) for k,a in pred.items()}
    metrics = dict(model_version=meta["model_version"], model_sha256=meta["sha256"],
                   first=utc(d["t"].min()), last=utc(d["t"].max()), days=daily, results=results,
                   mean_confidence=float(p[np.arange(len(y)),pred["model"]+1].mean()),
                   coverage={k:read_json(MAN/f"{k}.json") for k in C["intervals_utc_exclusive_end"]})
    write_json(REPORT/"test.json",metrics)
    render(metrics)
    print("test", {k:r["macro_f1"] for k,r in results.items()})


if __name__=="__main__":
    with threadpool_limits(limits=4):
        main()
