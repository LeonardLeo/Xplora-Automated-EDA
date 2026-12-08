# Xplora-Automated EDA

Xplora-Automated EDA investigates tabular data locally and produces a structured analytical report. It is intended for the stage of a project where you need to understand what has been collected, how the fields relate to one another and what requires further investigation before the data is used.

Pass a pandas DataFrame or an uncompressed CSV file to `analyse()`. You receive a Python report object with JSON and self-contained HTML exports. No data is changed, uploaded or sent to an external analysis service.

## Interactive workspace preview

The workspace provides a navigable overview, individual field profiles and focused relationship matrices. The captures use an invented 100-row, 202-field stress-test dataset, with 40 missing values concentrated in one field. The test exercises search, pagination, correlation selection, clustering order, CSV export and mobile layouts.

![Development report overview](docs/screenshots/overview-1440.jpg)

[Column profile](docs/screenshots/profile-1440.jpg) · [Correlation matrix](docs/screenshots/relationships-1440.jpg) · [Clustered variables](docs/screenshots/clustered-1440.jpg) · [Mobile view](docs/screenshots/overview-390.jpg)

[Browser verification](https://github.com/LeonardLeo/Xplora-Automated-EDA/actions/runs/48045173429) · [Development branch](https://github.com/LeonardLeo/Xplora-Automated-EDA/tree/portfolio/csv-profiling)

The library is still in development and has not been released.

## Installation

Python 3.10–3.12 is currently tested. From a checkout of the development branch:

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

Version 0.1.0 is unreleased. The distribution has been built and installed in clean environments; do not install an unrelated package of the same name from a public index.

## Quickstart

```python
import pandas as pd
from xplora_eda import analyse

data = pd.DataFrame({
    "site": ["north"] * 30 + ["south"] * 30,
    "amount": [None] * 30 + [float(i) for i in range(30)],
    "transaction_id": range(60),
})

report = analyse(
    data,
    missing_investigation=True,
    subgroup_column="site",
    subgroup_fields=("amount",),
    identifier_columns=("transaction_id",),
)

print(report.to_dict()["fields"]["amount"])
report.to_json("analysis.json")
report.to_html("analysis.html")
```

The invented example concentrates missing amounts within one site. The report describes the pattern and its support, and suggests investigating the collection process; it does not fill missing values. Run `python examples/quickstart.py` for the tested version.

For a CSV file:

```bash
xplora-eda examples/example.csv --target sales --output results
```

The command line offers basic profiling controls. Use the Python API for advanced investigations.

## Analytical capabilities

| Area | Available diagnostics |
| --- | --- |
| Data profile | Types, semantic suggestions, finite numeric summaries, quantiles, histograms, category counts and datetime ranges |
| Data quality | Missingness, repeated rows, constant fields, nonfinite values, IQR flags and missingness-pattern investigations |
| Relationships | Pearson and Spearman heatmaps, mixed-type associations, target associations, subgroup profiles and stratified Spearman |
| Distribution shape | Bounded KDE peak screening at three bandwidths, robust skewness and optional Wilson intervals for missing proportions |
| Multivariate analysis | Standardised complete-case PCA, MAD-scaled distance and regularised covariance screening |
| Time series | Missing or repeated timestamps, exact elapsed-time lags, independent grouped series, Theil–Sen trends and seasonal phase summaries |
| Identifiers and targets | Uniqueness, identifier-name and leading-zero signals; exact observed target-copy checks |
| Evidence | Structured investigation suggestions with diagnostic paths, support and stated thresholds |

Optional analyses are explicitly enabled. Full column summaries use all input rows; relationship diagnostics are bounded by configurable samples. The report records its settings, observation counts, skipped comparisons and limits.

## Reading the results

Numeric summaries distinguish missing values from infinities. Associations and anomaly flags describe the available observations; they are not evidence of causality, proof of leakage or a reason to remove a record automatically. A strong missingness association does not identify the mechanism that produced the missing values. KDE peaks are bandwidth-dependent. Wilson intervals require independent sampling assumptions. For categorical class labels encoded as numbers, specify `task="classification"`.

The HTML report includes keyboard-expandable sections, signed heatmaps, horizontally scrollable tables and links to advanced diagnostics. Category and group labels are omitted by default. Column names, aggregates and report metadata can still be sensitive; review exports before sharing.

## Practical verification

The numerical reference workflow compares correlations and PCA variance with SciPy and scikit-learn. On the bundled Wine dataset (178 observations), the pooled alcohol–colour-intensity Spearman coefficient is 0.635; the within-cultivar coefficients range from 0.257 to 0.443. The values are descriptive and each group calculation is cross-checked.

The combined Xplora [operational-data case](https://github.com/LeonardLeo/Xplora/actions/runs/47793155076) analyses 17,379 hourly Capital Bikeshare records. It identifies 165 absent slots against an explicitly defined complete-hour grid, and reconciles 731 daily totals. Source: Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository, [DOI 10.24432/C5W894](https://doi.org/10.24432/C5W894), CC BY 4.0. The complete grid is a case-study policy, not a guarantee made by the publisher.

## Documentation

- [API reference and interpretation](docs/api.md)
- [Release checklist](docs/release-checklist.md)
- [Xplora parent library](https://github.com/LeonardLeo/Xplora)

Full profiling requires in-memory tabular data. Optional streaming CSV token inspection is not a full streaming EDA engine. Supported runtime dependencies are pandas, NumPy and SciPy. The project licence and public release remain subject to maintainer approval.

## Interactive workspace (development)

`report.to_interactive_html('workspace.html')` adds an offline, section-based workspace with searchable paginated tables, column selection, focused heatmaps and lazy detail navigation. `to_html()` retains the static report. The new interface is opt-in during browser and usability verification; analytical coverage does not change.

See [interactive reporting guide](docs/interactive.md) for display controls, limits and export semantics.
