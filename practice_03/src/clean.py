"""Clean the January Citi Bike teaching snapshot and save its quality report."""

# Реализация функций учебного шаблона подготовлена с помощью OpenAI Codex.

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data/raw/citibike_202401_teaching_raw.csv"
PROCESSED_DIR = PROJECT_ROOT / "data/processed"
COORDINATE_COLUMNS = ["start_lat", "start_lng", "end_lat", "end_lng"]
STATION_ID_COLUMNS = ["start_station_id", "end_station_id"]
EXPECTED_RIDEABLE_TYPES = {"classic_bike", "electric_bike"}
EXPECTED_MEMBER_TYPES = {"member", "casual"}
CRITICAL_COLUMNS = ["ride_id", "rideable_type", "started_at", "ended_at", "member_casual"]
WEEKDAYS = dict(enumerate(("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")))
LOCAL_TIMESTAMP = r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?"


def log_step(
    journal: list[dict],
    step: str,
    before: int,
    after: int,
    decision: str,
) -> None:
    """Добавляет одну строку в журнал очистки."""
    journal.append(
        {
            "step": step,
            "rows_before": before,
            "rows_after": after,
            "rows_removed": before - after,
            "decision": decision,
        }
    )


def convert_types(df, journal):
    before = len(df)
    out = df.copy()

    if out[CRITICAL_COLUMNS].isna().any().any():
        raise ValueError("Есть пропуски в критических полях поездки")
    if out["ride_id"].astype("string").str.strip().eq("").any():
        raise ValueError("Есть пустой ride_id")

    # Сравниваем версии до преобразования, которое может уравнять «40.7» и «40.70».
    repeated = out.loc[out["ride_id"].duplicated(keep=False)].drop_duplicates()
    conflicts = repeated.loc[repeated["ride_id"].duplicated(), "ride_id"].unique()
    if len(conflicts):
        examples = ", ".join(map(str, conflicts[:5]))
        raise ValueError(f"Конфликтующие строки с одинаковым ride_id: {examples}")

    for column in ("started_at", "ended_at"):
        original = out[column].astype("string")
        parsed = pd.to_datetime(original, format="ISO8601", errors="coerce")
        if not original.str.fullmatch(LOCAL_TIMESTAMP).all() or parsed.isna().any():
            raise ValueError(f"Некорректная дата или время в {column}")
        out[column] = parsed

    for column in COORDINATE_COLUMNS:
        original = out[column]
        parsed = pd.to_numeric(original, errors="coerce").astype(float)
        if (original.notna() & ~np.isfinite(parsed)).any():
            raise ValueError(f"Некорректная координата в {column}")
        out[column] = parsed

    string_columns = ["ride_id", "start_station_name", "end_station_name", *STATION_ID_COLUMNS]
    out[string_columns] = out[string_columns].astype("string")
    log_step(journal, "01_convert_types", before, len(out),
             "Даты и координаты преобразованы; ID сохранены строками; ошибки парсинга не скрыты.")
    return out


def drop_exact_duplicates(df, journal):
    before = len(df)
    out = df.drop_duplicates().copy()
    log_step(journal, "02_drop_exact_duplicates", before, len(out),
             "Удалены только полные копии строк.")
    return out


def add_duration(df, journal):
    before = len(df)
    out = df.copy()
    out["duration_sec"] = (out["ended_at"] - out["started_at"]).dt.total_seconds()
    out["duration_minutes"] = out["duration_sec"] / 60
    log_step(journal, "03_add_duration", before, len(out),
             "Длительность вычислена из меток времени.")
    return out


def drop_impossible_durations(df, journal):
    before = len(df)
    out = df.loc[~df["duration_sec"].le(0)].copy()
    log_step(journal, "04_drop_impossible_durations", before, len(out),
             "Удалены только длительности <= 0.")
    return out


def handle_missing_locations(df, journal):
    before = len(df)
    out = df.copy()
    for endpoint in ("start", "end"):
        name = f"{endpoint}_station_name"
        columns = [name, f"{endpoint}_lat", f"{endpoint}_lng"]
        out[f"{endpoint}_location_missing"] = out[columns].isna().any(axis=1)
        out[name] = out[name].fillna("unknown")
    out["has_complete_coordinates"] = out[COORDINATE_COLUMNS].notna().all(axis=1)
    log_step(journal, "05_handle_missing_locations", before, len(out),
             "Поездки сохранены; пропуски помечены; координаты не импутированы.")
    return out


def add_time_and_ride_features(df, journal):
    before = len(df)
    out = df.copy()
    start = out["started_at"].dt
    weekday = start.dayofweek
    out["start_date"] = start.strftime("%Y-%m-%d").astype("string")
    out["start_hour"] = start.hour
    out["start_weekday"] = weekday.map(WEEKDAYS).astype("string")
    out["is_weekend"] = weekday.ge(5)
    out["is_long_ride"] = out["duration_sec"].gt(24 * 60 * 60)
    out["is_same_station"] = out["start_station_id"].eq(out["end_station_id"]).fillna(False).astype(bool)
    log_step(journal, "06_add_time_and_ride_features", before, len(out),
             "Добавлены время, длинная поездка и возврат на ту же станцию.")
    return out


def add_straight_distance(df: pd.DataFrame, journal: list[dict]) -> pd.DataFrame:
    """Считает расстояние по прямой в км; это не расстояние по дорогам."""
    before = len(df)
    out = df.copy()

    lat1, lon1, lat2, lon2 = np.radians(out[COORDINATE_COLUMNS].to_numpy(dtype=float).T)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    # Защитим квадратный корень от округления a чуть выше 1.
    a = np.clip(a, 0, 1)
    out["straight_distance_km"] = 6371.0088 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    out.loc[~out["has_complete_coordinates"], "straight_distance_km"] = np.nan

    log_step(
        journal,
        "07_add_straight_distance",
        before,
        len(out),
        "Haversine по координатам; при пропусках расстояние остаётся NaN; дорожная сеть не моделируется.",
    )
    return out


def validate(df, journal):
    before = len(df)

    assert df[CRITICAL_COLUMNS].notna().all().all(), "Есть пропуски в критических полях"
    assert df["ride_id"].astype("string").str.strip().ne("").all(), "Есть пустой ride_id"
    assert df["ride_id"].is_unique, "ride_id не уникален"
    assert df["duration_sec"].gt(0).all(), "Длительность должна быть положительной"
    assert df["rideable_type"].isin(EXPECTED_RIDEABLE_TYPES).all(), "Неизвестный тип велосипеда"
    assert df["member_casual"].isin(EXPECTED_MEMBER_TYPES).all(), "Неизвестный тип пользователя"

    # Учебный прямоугольник для района Нью-Йорка, выбранный для этой практики.
    for endpoint in ("start", "end"):
        assert df[f"{endpoint}_lat"].dropna().between(40, 41).all(), f"Широта {endpoint} вне границ"
        assert df[f"{endpoint}_lng"].dropna().between(-75, -73).all(), f"Долгота {endpoint} вне границ"
    distance = df["straight_distance_km"]
    assert distance.notna().eq(df["has_complete_coordinates"]).all(), "Пропуски в расстоянии не совпадают с пропусками координат"
    assert distance.dropna().ge(0).all(), "Расстояние должно быть неотрицательным"

    log_step(journal, "08_validate", before, len(df),
             "Пройдены проверки ключа, полей, длительности, категорий и координат.")
    return df


def save_results(clean: pd.DataFrame, journal: pd.DataFrame, processed_dir: Path) -> dict:
    rows_raw = int(journal["rows_before"].iat[0])
    report = {
        "rows_raw": rows_raw,
        "rows_clean": len(clean),
        "rows_removed": rows_raw - len(clean),
        "ride_id_unique": bool(clean["ride_id"].is_unique),
        "start_location_missing": int(clean["start_location_missing"].sum()),
        "end_location_missing": int(clean["end_location_missing"].sum()),
        "incomplete_coordinates": int((~clean["has_complete_coordinates"]).sum()),
        "long_rides_over_24h": int(clean["is_long_ride"].sum()),
    }

    processed_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=processed_dir) as staging_dir:
        staging = Path(staging_dir)
        clean.to_csv(staging / "citibike_clean.csv", index=False, lineterminator="\n")
        journal.to_csv(staging / "cleaning_journal.csv", index=False, lineterminator="\n")
        report_text = json.dumps(report, ensure_ascii=False, indent=2)
        (staging / "quality_report.json").write_text(report_text + "\n", encoding="utf-8", newline="\n")
        for path in staging.iterdir():
            path.replace(processed_dir / path.name)
    return report


def main() -> None:
    raw = pd.read_csv(RAW_PATH, dtype=str, keep_default_na=False, na_values=[""])
    journal = []
    clean = (
        raw.pipe(convert_types, journal)
        .pipe(drop_exact_duplicates, journal)
        .pipe(add_duration, journal)
        .pipe(drop_impossible_durations, journal)
        .pipe(handle_missing_locations, journal)
        .pipe(add_time_and_ride_features, journal)
        .pipe(add_straight_distance, journal)
        .pipe(validate, journal)
    )
    report = save_results(clean, pd.DataFrame(journal), PROCESSED_DIR)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
