# Этап 0. Окружение и каркас проекта

**Даты:** 23–24.11.2026 · **ТЗ:** NFR-3, NFR-4, критерий приёмки 9

## Цель
Рабочее окружение Python 3.10+ и пустой каркас репозитория, в котором можно сразу писать код и тесты.

## Задачи
- [x] Поставить Python 3.10+ (системный — 3.9.6, не подходит): `brew install python@3.12` или `uv python install 3.12`.
- [x] Создать venv `.venv` в корне проекта.
- [x] `requirements.txt` с зафиксированными версиями: `pandas`, `numpy`, `scikit-learn`, `flask`, `matplotlib`, `pytest`.
- [x] Создать структуру каталогов из [README](README.md#целевая-структура-репозитория): `forecast/`, `app/`, `scripts/`, `data/processed/`, `models/`, `reports/`, `tests/`.
- [x] `forecast/config.py`: список станций (`КС-15`, `КС-16`, `КС-17`, `КС-19`), пути к сырым и обработанным данным и моделям, `STEP_HOURS = 2`, `HORIZON_HOURS = 24`, `TEST_FRACTION = 0.2`, `RANDOM_STATE`.
- [x] `git init`, `.gitignore` (`.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `.DS_Store`).
- [x] Решить, что делать с сырыми папками с битыми именами (`ГРС/`, `weather/`, `Автоплан*/`): в MVP не нужны → не коммитить либо коммитить как есть. Station CSV лежат с нормальными именами.
- [x] Пустой `tests/test_smoke.py`, чтобы проверить, что `pytest` запускается.

## Артефакты
`requirements.txt`, `forecast/config.py`, каркас каталогов, `.gitignore`.

## Готово, когда
- `python --version` в venv ≥ 3.10;
- `pip install -r requirements.txt` проходит на чистом venv;
- `pytest` зелёный.
