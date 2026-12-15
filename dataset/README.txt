TEA LEAF COLLECTION PROJECT - DATASET (CM4607 Part A)
=====================================================

1) tea_production_monthly_2015_2023.csv   -> used to TRAIN THE ML MODEL (target = high_kg)
   108 rows = 9 years x 12 months (Jan 2015 - Dec 2023).
   Columns:
     year, month   : the month
     high_kg       : Sri Lanka HIGH-grown tea produced that month (kg of made tea). Haputale is high-grown.
     medium_kg     : medium-grown tea (kg)
     low_kg        : low-grown tea (kg)
     total_kg      : all of Sri Lanka (kg) - includes a small green tea amount, so total is a bit more than high+medium+low
   Source: Forbes & Walker Tea Brokers, "Sri Lanka Tea Production" yearly summary PDFs, monthly table
     https://www.forbestea.com/pdf/SRI%20LANKA%20TEA%20PRODUCTION%20SUMMAY%202015.pdf   (change the year: 2015 ... 2023)
   Notes: the PDF labels the numbers "MONTHLY QUANTITY" (kg). A few cells in the PDFs had typing errors
     (e.g. "4.978,254") and were read as 4,978,254. 2024 and 2025 summaries were not online.
     Feb 2015 total in the PDF looks mistyped (parts don't add to the total) - do not use total_kg for that month.

2) weather_haputale_daily_2015_2023.csv   -> ML INPUTS (YOU DOWNLOAD THIS - one click)
   Open this link in your browser; it downloads a CSV:
   https://archive-api.open-meteo.com/v1/archive?latitude=6.7678&longitude=80.9586&start_date=2015-01-01&end_date=2023-12-31&daily=precipitation_sum,temperature_2m_mean,temperature_2m_max,temperature_2m_min&timezone=Asia%2FColombo&format=csv
   Columns: time (date), precipitation_sum (mm), temperature_2m_mean / max / min (deg C)
   Source: Open-Meteo Historical Weather API (free, ERA5 reanalysis), location = Haputale town.
   Then group by month (total rain, mean temperature) and join to file 1 on year + month.

3) collection_points.csv   -> GA INPUT (where the lorry goes)
   The factory (id 0) + 10 collection points.
   Columns:
     id, name, type             : point number (0 = factory), name, factory or collection point
     latitude, longitude        : location (Wikipedia / Mapcarta). Factory, Adisham and Lipton's Seat are approximate.
     elevation_m                : height above sea level (used for fuel and quality score)
     normal_leaf_kg_per_day     : ASSUMED normal leaf amount (total 3,000 kg/day). The ML prediction scales it up/down.
     supplier_type              : ASSUMED - estate (has a leaf shed) or smallholder (no shed, leaf waits in sacks)
     quality_score_1to5         : how valuable the leaf is (higher elevation = better tea)
     urgency_score_1to5         : how fast the leaf spoils if it waits (smallholder / warmer = more urgent)
     importance_value_1to10     : quality + urgency = how important it is to collect this point's leaf quickly.
                                  Used as a weight in the freshness-loss objective.

4) model_parameters.csv   -> GA INPUT (lorry, fuel, salary, freshness numbers)
   Every number is marked REAL (with source) or ASSUMED (with reason).

5) Road distances (still to download): OpenRouteService Matrix API (free key) - 11 x 11 table of
   distances (m) and travel times (s) between the points in file 3.
   https://openrouteservice.org/dev/#/api-docs/v2/matrix
