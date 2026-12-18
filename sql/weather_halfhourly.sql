-- Hourly temperature -> 30-min grid: each hourly value is applied to :00 and :30.
-- Placeholder: {weather_csv} = path to weather_hourly_darksky.csv.
WITH hourly AS (
    SELECT time_bucket(INTERVAL 1 HOUR, CAST("time" AS TIMESTAMP)) AS hr,
           avg(CAST(temperature AS DOUBLE))                         AS temperature
    FROM read_csv('{weather_csv}', header = true)
    GROUP BY hr
)
SELECT hr + k * INTERVAL 30 MINUTE AS ts, temperature
FROM hourly, (VALUES (0), (1)) AS t(k)
