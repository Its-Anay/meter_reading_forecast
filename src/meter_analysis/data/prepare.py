"""Raw CSVs -> data/processed/readings.parquet (regular 30-min grid per household)."""

import duckdb

from meter_analysis.config import MIN_COVERAGE, RAW_DIR, READINGS_PATH, SQL_DIR

MAX_WEATHER_STALENESS = "3 hours"  # forward-fill hourly weather over short gaps only

BUILD_GRID = f"""
CREATE TABLE grid AS
WITH span AS (
    SELECT household_id, min(ts) AS t0, max(ts) AS t1 FROM clean GROUP BY 1
),
full_grid AS (
    SELECT household_id, unnest(generate_series(t0, t1, INTERVAL 30 MINUTE)) AS ts FROM span
),
joined AS (
    SELECT g.household_id, g.ts, c.kwh
    FROM full_grid g LEFT JOIN clean c USING (household_id, ts)
),
kept AS (
    SELECT household_id FROM joined
    GROUP BY 1 HAVING count(kwh) >= {MIN_COVERAGE} * count(*)
)
SELECT j.household_id, j.ts, j.kwh, k.household_id IS NOT NULL AS kept FROM joined j
LEFT JOIN kept k USING (household_id)
"""

FINAL = f"""
SELECT
    g.household_id,
    g.ts,
    g.kwh,
    CASE WHEN g.ts - w.ts <= INTERVAL {MAX_WEATHER_STALENESS} THEN w.temperature END
        AS temperature,
    CAST(g.ts AS DATE) IN (SELECT CAST("Bank holidays" AS DATE) FROM holidays) AS is_holiday,
    h.stdorToU AS tariff,
    CASE WHEN h.Acorn_grouped = 'ACORN-' THEN 'ACORN-U' ELSE h.Acorn_grouped END AS acorn_group
FROM grid g
LEFT JOIN households h ON h.LCLid = g.household_id
ASOF LEFT JOIN weather w ON g.ts >= w.ts
WHERE g.kept
ORDER BY g.household_id, g.ts
"""


def build(glob: str, con: duckdb.DuckDBPyConnection | None = None) -> duckdb.DuckDBPyConnection:
    """Run the cleaning SQL over `glob`, registering a `clean` table."""
    con = con or duckdb.connect()
    sql = (SQL_DIR / "clean_readings.sql").read_text().format(glob=glob)
    con.execute(f"CREATE OR REPLACE TABLE clean AS {sql}")
    return con


def main() -> None:
    con = build(str(RAW_DIR / "halfhourly_dataset/halfhourly_dataset/block_*.csv"))
    n_raw = con.execute(
        f"SELECT count(*) FROM read_csv('{RAW_DIR}/halfhourly_dataset/halfhourly_dataset/"
        "block_*.csv', all_varchar=true)"
    ).fetchone()[0]
    n_clean = con.execute("SELECT count(*) FROM clean").fetchone()[0]

    wsql = (SQL_DIR / "weather_halfhourly.sql").read_text().format(
        weather_csv=RAW_DIR / "weather_hourly_darksky.csv"
    )
    con.execute(f"CREATE TABLE weather AS {wsql}")
    con.execute(f"CREATE TABLE holidays AS SELECT * FROM read_csv('{RAW_DIR}/uk_bank_holidays.csv')")
    con.execute(
        f"CREATE TABLE households AS SELECT * FROM read_csv('{RAW_DIR}/informations_households.csv')"
    )
    con.execute(BUILD_GRID)

    READINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({FINAL}) TO '{READINGS_PATH}' (FORMAT parquet, COMPRESSION zstd)")

    n_hh, n_drop = con.execute(
        "SELECT count(DISTINCT household_id) FILTER (kept), "
        "count(DISTINCT household_id) FILTER (NOT kept) FROM grid"
    ).fetchone()
    rows, t0, t1, miss, tmiss = con.execute(
        f"SELECT count(*), min(ts), max(ts), 100*avg((kwh IS NULL)::INT), "
        f"100*avg((temperature IS NULL)::INT) FROM '{READINGS_PATH}'"
    ).fetchone()
    print(f"raw rows: {n_raw:,}  -> clean rows: {n_clean:,} ({n_raw - n_clean:,} dropped/dupes)")
    print(f"households kept: {n_hh}  dropped (<{MIN_COVERAGE:.0%} coverage): {n_drop}")
    print(f"date range: {t0} .. {t1}")
    print(f"rows: {rows:,}  kwh missing: {miss:.2f}%  temperature missing: {tmiss:.2f}%")
    print(f"parquet: {READINGS_PATH} ({READINGS_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
