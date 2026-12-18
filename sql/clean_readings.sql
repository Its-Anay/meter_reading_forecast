-- Raw half-hourly block CSVs -> typed, valid, deduplicated readings.
-- Placeholder: {glob} = path/glob of the block CSV files.
SELECT household_id, ts, kwh
FROM (
    SELECT
        trim(LCLid)                                        AS household_id,
        -- floor to the 30-min grid (raw has fractional seconds)
        time_bucket(INTERVAL 30 MINUTE, CAST(tstp AS TIMESTAMP)) AS ts,
        -- energy is a string with ' 0.123 ' padding and literal 'Null'
        TRY_CAST(trim("energy(kWh/hh)") AS DOUBLE)         AS kwh
    FROM read_csv('{glob}', header = true, all_varchar = true)
)
WHERE kwh IS NOT NULL AND kwh >= 0 AND ts IS NOT NULL AND household_id <> ''
-- deduplicate (household_id, ts): keep the highest reading
QUALIFY row_number() OVER (PARTITION BY household_id, ts ORDER BY kwh DESC) = 1
