-- Household-day profiles: one row per household-day with exactly 48 non-null readings.
-- Placeholder: {readings} = path to readings.parquet.
-- `readings` is the ordered 48-slot list consumed by the Python feature code;
-- total / peak / night_base (mean 00:00-05:00) are simple aggregates for EDA.
SELECT
    household_id,
    CAST(ts AS DATE)                                    AS day,
    list(kwh ORDER BY ts)                               AS readings,
    sum(kwh)                                            AS total,
    max(kwh)                                            AS peak,
    avg(kwh) FILTER (WHERE hour(ts) < 5)                AS night_base
FROM read_parquet('{readings}')
GROUP BY household_id, CAST(ts AS DATE)
HAVING count(kwh) = 48 AND count(*) = 48
ORDER BY household_id, day
