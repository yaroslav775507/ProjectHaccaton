# Независимая проверка запуска и контейнеризации · 1m (v2)

## Среда проверки
- Хост: Windows (Docker Desktop, Linux-контейнеры)
- Образ: `python:3.12-slim` (CPU-only, `OMP_NUM_THREADS=2`)
- Зависимости: очищенный кроссплатформенный `requirements.txt` (удалены macOS-специфичные пакеты вроде `appnope` и стек Jupyter) + `requirements-dev.txt` для тестов и графиков; точные версии core-библиотек (`scikit-learn==1.7.2`, `numpy==2.2.6`, `pandas==2.2.3`, `joblib==1.6.0`) сохранены для совместимости с манифестами.
- Артефакты: проверены доверенные файлы моделей (`direction-1m-v2.joblib`, `direction-1m-v2-flat.joblib`, `direction-1m-v1.joblib`), смонтированные read-only в `/app/artifacts`.
- Актуальность проверки: первичная верификация всех трёх вариантов выполнена на базовом релизе; повторная проверка после изоляции `dashboard/`, добавления клиента API MarketScreener и GitHub Actions CI выполнена **21.12.2026** на коммите `e8c8e56`.

## Результаты прогонов в чистом контейнере (`main` @ `e8c8e56`)

| Проверка | Команда | Результат |
|---|---|---|
| Исключение секретов | Проверка `.gitignore` и `.dockerignore` | `.env`, `.env.*`, `**/.env` исключены из Git и контекста сборки |
| Сборка образа | `docker build -t marketscreener-1m:v2 .` | Успешно (`python:3.12-slim`) |
| Автотесты | `python -m pytest -q` | `82 passed, 2 skipped` за `5.10s` (включая тесты контракта и API MarketScreener; ранее `44 passed, 2 skipped` за `3.62s`) |
| Сквозное демо | `python -m src.demo` | `OK`, `NEUTRAL`, `modelVersion=direction-1m-v2-1a93b762f7aa` |
| HTTP smoke-тест | `python -m deployment.smoke` | `/health` OK, `/ready` OK, `/v1/direction`: `STALE` / `NEUTRAL` / `DUPLICATE` |
| Replay CLI (`v2`) | `python -m src.infer fixtures/ready.json --replay --variant v2` | `OK`, `NEUTRAL` (`direction-1m-v2-1a93b762f7aa`) |
| Replay CLI (`flat`, базовый прогон) | `python -m src.infer fixtures/ready.json --replay --variant flat` | `OK`, `NEUTRAL` (`direction-1m-v2-flat-41cfe4503d46`) |
| Replay CLI (`v1`, базовый прогон) | `python -m src.infer fixtures/ready.json --replay --variant v1` | `OK`, `SELL_HOLD` (`direction-1m-v1-09998e431f18`) |
| HTTP-сервис + Docker healthcheck | `GET /health`, `GET /ready`, `POST /v1/direction` | Статус контейнера `Up (healthy)`, `/health` и `/ready` — OK (`direction-1m-v2-1a93b762f7aa`), на базовом прогоне `STALE` за `0.15 ms` с JSON-логом |
| Персистентность состояния | Монтирование `./runtime:/app/runtime` | Файл `runtime/state.sqlite3` создан и сохранён на хосте после удаления контейнера |
| Live-клиент API (shadow-режим) | `docker run --rm -e MS_API_USERNAME=... -e MS_API_PASSWORD=... -v "${PWD}/artifacts:/app/artifacts:ro" marketscreener-1m:v2 python -m src.live --once` | Успешное подключение к API (`model-window-64x6-v1`), получено 33 окна в состоянии `WARMUP` (`gap_detected` / `stale_data`), сервис корректно вернул `NO_SIGNAL` |

## Замечания и ограничения проверки
- **2 пропущенных теста (`skipped`)** относятся к сверке исторических окон на локальном кэше `.cache/`, который требует исходных CSV от организатора. В контейнерной проверке без сырых CSV эти два теста честно помечены как пропущенные.
- **Передача весов моделей и CI:** `artifacts/*.joblib` исключены из Git через `.gitignore`, поэтому в GitHub Actions (`.github/workflows/ci.yml`) тесты модели, `demo` и `smoke` пропускаются, а их прохождение с реальными артефактами подтверждается локально и в чистом Docker-контейнере. Для воспроизведения из свежего `git clone` архив весов передаётся отдельно.
- **Доступ к API из контейнера на Windows:** Docker Desktop монтирует файлы с NTFS внутрь Linux-контейнера с правами `0777`, из-за чего чтение смонтированного `.venv/.env` отклоняется проверкой безопасности (`UNSAFE_CREDENTIAL_FILE`, требуется `0600`). На Windows учётные данные следует передавать через переменные окружения (`-e MS_API_USERNAME` / `-e MS_API_PASSWORD`) или `--env-file`.
