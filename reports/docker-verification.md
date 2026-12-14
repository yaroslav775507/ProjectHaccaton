# Независимая проверка запуска и контейнеризации · 1m (v2)

## Среда проверки
- Хост: Windows (Docker Desktop, Linux-контейнеры)
- Образ: `python:3.12-slim` (CPU-only, `OMP_NUM_THREADS=2`)
- Зависимости: очищенный кроссплатформенный `requirements.txt` (удалены macOS-специфичные пакеты вроде `appnope` и стек Jupyter) + `requirements-dev.txt` для тестов и графиков; точные версии core-библиотек (`scikit-learn==1.7.2`, `numpy==2.2.6`, `pandas==2.2.3`, `joblib==1.6.0`) сохранены для совместимости с манифестами.
- Артефакты: проверены все три доверенных файла (`direction-1m-v2.joblib`, `direction-1m-v2-flat.joblib`, `direction-1m-v1.joblib`), смонтированные read-only в `/app/artifacts`.

## Результаты прогонов в чистом контейнере

| Проверка | Команда | Результат |
|---|---|---|
| Сборка образа | `docker build -t marketscreener-1m:v2 .` | Успешно (`python:3.12-slim`) |
| Автотесты | `python -m pytest -q` | `44 passed, 2 skipped` (3.62s) |
| Сквозное демо | `python -m src.demo` | `OK`, `NEUTRAL`, `modelVersion=direction-1m-v2-1a93b762f7aa` |
| HTTP smoke-тест | `python -m deployment.smoke` | `/health` OK, `/ready` OK, `STALE` / `NEUTRAL` / `DUPLICATE` |
| Replay CLI (`v2`) | `python -m src.infer fixtures/ready.json --replay --variant v2` | `OK`, `NEUTRAL` (`direction-1m-v2-1a93b762f7aa`) |
| Replay CLI (`flat`) | `python -m src.infer fixtures/ready.json --replay --variant flat` | `OK`, `NEUTRAL` (`direction-1m-v2-flat-41cfe4503d46`) |
| Replay CLI (`v1`) | `python -m src.infer fixtures/ready.json --replay --variant v1` | `OK`, `SELL_HOLD` (`direction-1m-v1-09998e431f18`) |
| HTTP-сервис + Docker healthcheck | `GET /health`, `GET /ready`, `POST /v1/direction` | Статус контейнера `Up (healthy)`, `STALE` за `0.15 ms`, структурированный JSON-лог |
| Персистентность состояния | Монтирование `./runtime:/app/runtime` | Создан и сохранён `runtime/state.sqlite3` после остановки контейнера |

## Замечания и ограничения проверки
- **2 пропущенных теста (`skipped`)** относятся к сверке исторических окон на локальном кэше `.cache/`, который требует исходных CSV от организатора. В контейнерной проверке без сырых CSV эти два теста честно помечены как пропущенные.
- **Передача весов моделей:** `artifacts/*.joblib` исключены из Git через `.gitignore`, поэтому для воспроизведения из свежего `git clone` архив моделей необходимо передавать отдельно (например, через GitHub Releases или архив из `deployment.package`).
