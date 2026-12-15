# Практика 3. Анализ поездок Citi Bike

[Ноутбук с расчётами и ответами](notebooks/03_citibike_ready.ipynb) · [Журнал очистки](results/cleaning_journal.csv) · [Отчёт о качестве данных](results/quality_report.json)

Из 251 381 записи удалены 750 полных копий. В выборке осталось 250 631 поездка. Если исключить поездки с неполными координатами, из 80 аренд дольше суток останется только 4. Поэтому при сравнении длительности поездок я сохранил строки с пропусками координат.

## Повторный запуск

Команды выполняются из папки `practice_03`. Для просмотра результатов достаточно открыть ноутбук на GitHub. Для повторного расчёта положите учебный файл `citibike_202401_teaching_raw.csv` в `data/raw/`. Большие CSV в репозиторий не включены.

### JupyterLab

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab notebooks/03_citibike_ready.ipynb
```

В JupyterLab выберите **Restart Kernel and Run All Cells**. Первая проверка уникальности показывает ожидаемое сообщение о повторах. После очистки ключ проверяется повторно.

### Docker

```bash
docker compose up --build
```

Ноутбук и контейнер используют [один скрипт очистки](src/clean.py). Оба варианта создают в `data/processed/` файлы `citibike_clean.csv`, `cleaning_journal.csv` и `quality_report.json`.
