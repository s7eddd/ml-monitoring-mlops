# Production ML Monitoring and MLOps Pipeline

A model that works on launch day can quietly get worse every month after. This project builds the system that catches that: it validates incoming data, detects data drift and concept drift, raises alerts, and retrains and promotes a new model through the MLflow model registry when the rules say it should.

To make it realistic, a bike demand model is trained on winter data (January to March 2011) and then "deployed" for the rest of the year. Each month arrives as a real production batch. As the seasons change, the data drifts and the model breaks, and the monitoring has to notice and fix it.

```mermaid
xychart-beta
    title "Monthly error in production (MAE, bikes per hour)"
    x-axis [Apr, May, Jun, Jul, Aug, Sep, Oct, Nov, Dec]
    y-axis "MAE" 0 --> 100
    line [48.7, 79.6, 88.8, 78.0, 83.8, 82.5, 71.3, 58.3, 50.6]
    line [48.7, 58.7, 34.8, 38.7, 39.7, 34.6, 33.2, 47.8, 37.2]
```

*Upper line: static model, never retrained. Lower line: monitored model, retrained when the alerts said so (April, May, August, September, November and December).*

## Results

| | Static model (never retrained) | Monitored model |
|---|---|---|
| Average monthly MAE (bikes per hour) | 71.3 | **41.5** |
| Average monthly R² | 0.47 | **0.78** |

Monitoring and retraining cut the average error by **42%** across April to December. Over the 9 production months the pipeline raised **27 alerts** and promoted **6 new model versions**, every one of which beat the previous champion on unseen data before it was promoted.

The initial model reached an MAE of 19.8 and R² of 0.82 on held out March data, so the drop after deployment is entirely caused by the world changing, not by a bad model.

## What the pipeline does each month

| Step | What happens | Tools |
|---|---|---|
| 1. Data validation | Checks schema, missing values, physical ranges and unknown categories. Broken rows are quarantined before the model sees them. | pandas |
| 2. Data drift | Compares every feature with the champion's training data using PSI, Kolmogorov Smirnov, Jensen Shannon distance and chi square tests. | scipy |
| 3. Performance | Once the real demand is known, measures MAE, RMSE and R² and compares them with the model's baseline. | scikit-learn |
| 4. Concept drift | Runs a streaming Page Hinkley detector over the hourly errors to catch the moment the model starts failing. | custom implementation |
| 5. Alerting | Writes a severity graded alert log and can post to a Slack or Teams webhook. | JSON, webhooks |
| 6. Retraining | Trains a challenger on the latest 3 months, compares it with the champion on data the challenger never saw, and promotes it only if it is at least 2% better. | LightGBM, MLflow registry |
| 7. Reporting | Produces charts, CSV summaries and a self contained HTML report. | matplotlib |

Every threshold lives in [`config.yaml`](config.yaml), so the rules can be tuned without touching code.

## Retraining rules

A challenger is trained when either:

* the error is more than **25% worse** than the model's baseline, or
* at least **2 features drift** (PSI of 0.25 or more) **and** the Page Hinkley detector fires.

In June, July and October the data still drifted, but performance stayed within limits and no concept drift alarm fired, so the pipeline correctly decided **not** to retrain. Retraining only when it is needed saves compute and avoids replacing a good model with a noisy one.

## Data drift

PSI by feature and month (0.25 or more counts as drift):

| Feature | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|
| temp | **4.02** | **4.96** | **5.90** | **7.44** | **6.54** | **2.46** | **5.43** | **7.32** | **4.31** |
| atemp | **3.62** | **4.59** | **5.69** | **7.12** | **6.23** | **2.42** | **5.46** | **7.24** | **4.26** |
| hum | **0.27** | **0.54** | **0.42** | **0.64** | **0.46** | **1.64** | 0.11 | 0.02 | **0.32** |
| windspeed | 0.06 | 0.22 | 0.17 | **0.27** | 0.09 | 0.09 | 0.05 | 0.06 | 0.02 |
| weathersit | 0.02 | 0.03 | 0.14 | **0.45** | 0.18 | **0.45** | 0.05 | 0.02 | 0.05 |

Hour, weekday, working day and holiday stay between 0.00 and 0.06 every month.

Temperature drives most of the drift. The model was trained on winter weather, and summer temperatures sit almost completely outside anything it had seen:

```mermaid
xychart-beta
    title "Share of hours by normalised temperature (%)"
    x-axis ["0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]
    y-axis "% of hours" 0 --> 45
    bar [2.5, 20.3, 42.6, 19.4, 11.3, 3.1, 0.8, 0.0, 0.0, 0.0]
    bar [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 27.8, 32.9, 30.8, 6.5]
```

*Left bars: training data (January to March). Right bars: July in production.*

PSI values far above 0.25 mean the two distributions barely overlap.

## Concept drift

```mermaid
xychart-beta
    title "Page Hinkley statistic in April, sampled daily"
    x-axis "Day of April" 1 --> 30
    y-axis "Statistic" 0 --> 7000
    line [0, 93, 199, 423, 655, 256, 0, 0, 0, 686, 924, 1280, 1031, 730, 580, 916, 801, 1044, 1070, 1012, 1499, 2117, 1811, 2898, 3613, 4252, 5114, 5816, 6410, 6936]
    line [2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500]
```

*The flat line is the alarm threshold (2,500).*

The Page Hinkley test tracks the running error hour by hour. In April it fired after 544 hours, which is around three weeks into the month and well before a monthly report would have shown the problem.

## Testing the validation layer

In October a broken weather feed is **deliberately injected** (clearly labelled in the code): 15% of humidity values go missing and 10% of temperatures arrive in Celsius instead of the normalised scale. The pipeline raised two critical data quality alerts, quarantined 172 rows and scored the rest. October's error stayed at 33.2, one of the lowest of the year, so bad data never reached the model.

## Project structure

```
ml-monitoring-mlops/
├── pipeline.py              # runs the full monthly simulation
├── config.yaml              # every threshold and setting
├── src/monitor/
│   ├── data.py              # loading, monthly batches, fault injection
│   ├── validation.py        # data quality checks
│   ├── drift.py             # PSI, KS, Jensen Shannon, chi square
│   ├── detectors.py         # Page Hinkley streaming detector
│   ├── model.py             # LightGBM training, scoring, MLflow logging
│   ├── retrain.py           # champion vs challenger
│   ├── alerts.py            # alert log and webhook
│   └── report.py            # charts and HTML report
├── data/                    # dataset (see data/README.md)
├── tests/                   # unit tests for drift, detection and validation
├── reports/                 # results: monthly summary, drift table, alert log
└── .github/workflows/ci.yml # runs the tests on every push
```

## Run it yourself

```bash
pip install -r requirements.txt
python pipeline.py      # runs the simulation and writes everything to reports/
pytest -q               # 9 unit tests
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs and model versions
```

Open `reports/monitoring_report.html` for the full report with charts and the alert log. The charts are also saved as SVG files in `reports/figures/`.

## Limitations and next steps

* The demand data has strong seasonality, so data drift fires almost every month. In a real system I would compare each month with the same season in previous years, so only unexpected drift raises an alert.
* Labels are assumed to arrive at the end of each month. Where labels are delayed, the pipeline would rely more on data drift and prediction drift.
* Next steps: schedule the pipeline with Airflow or Azure Data Factory, serve the champion model through an API, and add a Power BI dashboard on top of the monitoring tables.

## Data

UCI Bike Sharing Dataset (Fanaee T and Gama, 2013), hourly rentals in Washington D.C. for 2011, licensed CC BY 4.0. The copy used here comes from the ISLP Python package.

## Author

**Syed Abdullah Quadri** · [LinkedIn](https://www.linkedin.com/in/syed-abdullah-080a1430b/)
