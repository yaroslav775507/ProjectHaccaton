"""Read the pinned CSV bundle, verify integrity, cache only allowed fields."""
from collections import defaultdict, Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
from src.common import (SOURCE, CACHE, MAN, REPORT, FIELDS, STEP, C, ms, utc,
                        write_json, sha, code_hash)

HEADER = ["timestamp", "symbol", *FIELDS, "signal_barrier"]


def read_day(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"{path}: SHA-256 mismatch")
    if raw.split(b"\n", 1)[0].decode("utf-8-sig").strip().split(",") != HEADER:
        raise ValueError(f"{path}: wrong header")
    # Explicit allowlist. signal_barrier is never parsed as a feature or a label.
    df = pd.read_csv(BytesIO(raw), usecols=HEADER[:-1], keep_default_na=False,
                     dtype={"timestamp": "int64", "symbol": str, **dict.fromkeys(FIELDS, "float64")},
                     float_precision="round_trip")
    ts = df.timestamp.to_numpy()
    a = df[FIELDS].to_numpy()
    diff = np.diff(ts)
    start = ms(path.parent.name)
    if (not len(ts) or not (df.symbol == path.stem).all() or
            ts[0] < start or ts[-1] >= start + STEP*1440 or
            (ts % STEP != 0).any() or (diff <= 0).any()):
        raise ValueError(f"{path}: invalid symbol/date/grid/order or duplicate")
    _, op, hi, lo, cl, vol = a.T
    if (not np.isfinite(a).all() or (lo <= 0).any() or (vol < 0).any() or
            (lo > np.minimum(op, cl)).any() or (hi < np.maximum(op, cl)).any()):
        raise ValueError(f"{path}: invalid numeric data or OHLCV")
    info = dict(path=path.relative_to(SOURCE).as_posix(), sha256=digest, bytes=len(raw),
                rows=len(ts), first=int(ts[0]), last=int(ts[-1]),
                internal_missing=int((diff // STEP - 1).sum()),
                edge_minutes=int((ts[0]-start)//STEP + 1439-(ts[-1]-start)//STEP))
    return ts, a, info


def main():
    sums = SOURCE / "manifests/2026-10-sha256sums.txt"
    hashes = {k:v for v, k in (s.split("  ", 1) for s in sums.read_text().splitlines())}
    paths = sorted((SOURCE / "raw/marketscreener").glob("*/*.csv"))
    if not paths or {p.relative_to(SOURCE).as_posix() for p in paths} != set(hashes):
        raise ValueError("CSV list differs from the supplied manifest")
    by_symbol = defaultdict(list)
    for p in paths:
        by_symbol[p.stem].append(p)
    out = CACHE / "series"
    out.mkdir(exist_ok=True, parents=True)
    files, series = [], {}
    daily, counts = Counter(), Counter()
    for symbol, items in sorted(by_symbol.items()):
        dates, values = [], []
        for p in items:
            t, a, info = read_day(p, hashes[p.relative_to(SOURCE).as_posix()])
            dates.append(t)
            values.append(a)
            files.append(info)
            daily[p.parent.name] += len(t)
            counts[p.parent.name] += 1
        target = out / (symbol + ".npz")
        np.savez(target, timestamp=np.concatenate(dates), data=np.concatenate(values))
        series[symbol] = sha(target)
    missing = [f"2026-10-{d:02}" for d in range(1,32) if f"2026-10-{d:02}" not in daily]
    totals = {k:sum(f[k] for f in files) for k in ("bytes","rows","internal_missing","edge_minutes")}
    gaps = sum(f["internal_missing"] > 0 for f in files)
    metadata = dict(dataset=C["source"], reference_sha256=sha(sums),
                    audit_sha256=code_hash("src/data/audit.py","src/common.py"),
                    timestamp_unit="Unix ms UTC", step_ms=STEP, raw_columns=HEADER,
                    cache_columns=FIELDS, missing_dates=missing, files_with_gaps=gaps,
                    symbols=sorted(series), series_sha256=series, totals=totals, files=files)
    write_json(MAN/"dataset-manifest.json", metadata)
    table = "\n".join(f"| {d} | {counts[d]} | {daily[d]:,} |" for d in sorted(daily))
    REPORT.mkdir(exist_ok=True)
    (REPORT/"data-audit.md").write_text(f"""# Аудит MarketScreener · октябрь 2026

Проверено {len(files):,} CSV, {len(series)} инструментов, {len(daily)} суток, {totals['rows']:,} строк.
Период от {utc(min(f['first'] for f in files))} до {utc(max(f['last'] for f in files))}.
Нет дат {', '.join(missing)}. Контрольные суммы SHA-256 и список файлов совпадают с поставкой.

Во всех файлах проверены схема, инструмент, UTC-дата, минутная сетка, строгое возрастание
времени, конечность шести чисел, положительные цены, согласованность OHLC и объём ≥ 0.
Дубликатов и нарушений этих проверок нет. При нарушении сборка останавливается.
В {gaps} файлах внутри периода пропущено {totals['internal_missing']:,} минут по инструментам.
Ещё {totals['edge_minutes']:,} минут приходятся на края имеющихся файлов. Причины неизвестны.
Это не оценка потерь за отсутствующие дни или за время до листинга.

Исходники сохранены без изменений. В кэше один ряд на инструмент, только timestamp и
{', '.join(FIELDS)}. Поле signal_barrier присутствует в заголовке, происхождение не подтверждено.
Из-за риска утечки его значения не читаются, выбор строк от них не зависит.
rd_value взят из статической поставки. Его доступность на момент закрытия и совпадение
с динамической версией требуют подтверждения заказчика. Новые выгрузки не подмешивались.

Разрыв в минутной сетке начинает новый непрерывный участок. Через полночь участок
продолжается только при шаге ровно 60 секунд. Нет заполнения пропусков или синтетических баров.
Для расчёта покрытия после прогрева и разметки см. evaluation.md.

| Дата UTC | Инструменты | Строки |
|---|---:|---:|
{table}
""")
    print(totals, len(files), len(series), gaps)


if __name__ == "__main__":
    main()
