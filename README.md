# Xplora-Automated EDA

Xplora-Automated EDA investigates tabular data locally and produces a structured analytical report. It is intended for the stage of a project where you need to understand what has been collected, how the fields relate to one another and what requires further investigation before the data is used.

Pass a pandas DataFrame or an uncompressed CSV file to `analyse()`. You receive a Python report object with JSON and self-contained HTML exports. No data is changed, uploaded or sent to an external analysis service.

## Interactive investigation workspace

The example report uses the 178 observations and 13 measured features in the [UCI Wine dataset](https://doi.org/10.24432/C5PC7J), distributed with scikit-learn, together with the recorded cultivar label. These screenshots come from the Chromium verification workflow. The report runs offline and leaves the source data unchanged.

### Dataset overview

![Wine dataset overview with field composition and strongest Pearson relationships](docs/screenshots/overview.jpg)

### Column distribution

![Alcohol frequency histogram with observed counts and exact bin details](docs/screenshots/distribution.jpg)

### Numeric relationships

![Selectable correlation matrix with signed coefficients and paired sample sizes](docs/screenshots/relationships.jpg)

### Subgroup comparison

![Cultivar medians and interquartile ranges on a shared measurement scale](docs/screenshots/subgroups.jpg)

### Distribution exploration

![Distribution explorer with searchable field and frequency controls](docs/screenshots/distribution-explorer.jpg)

### Target analysis

![Target coverage and method-specific feature associations](docs/screenshots/target.jpg)

### Principal components

![Explained variance and selectable component weights](docs/screenshots/pca.jpg)

### Temporal diagnostics and missingness

The following two views use a generated 96-day test fixture rather than the Wine dataset, with a known weekly cycle and deliberately missing readings.

![Elapsed-time diagnostics and seasonal phase medians](docs/screenshots/temporal.jpg)

![Aggregate missingness pattern matrix](docs/screenshots/missingness.jpg)

### Mobile workspace

<img src="docs/screenshots/mobile.jpg" alt="Responsive EDA overview on a narrow screen" width="390">

[Browser and accessibility verification](https://github.com/LeonardLeo/Xplora-Automated-EDA/actions/runs/48092477819) · [Development implementation](https://github.com/LeonardLeo/Xplora-Automated-EDA/tree/portfolio/csv-profiling)

The library remains unreleased. The separate stress-test suite exercises wide datasets and large result tables.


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
report.to_interactive_html("workspace.html")
```

The invented example concentrates missing amounts within one site. The report describes the pattern, the observations behind it and possible collection issues. It does not fill missing values. Run `python examples/quickstart.py` for the tested version.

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

The HTML report includes keyboard-expandable sections, signed heatmaps, horizontally scrollable tables and links to advanced diagnostics. Category and group labels are omitted by default. Review column names, aggregates and metadata before sharing a report because they may contain sensitive information.

## Practical verification

The numerical reference workflow compares correlations and PCA variance with SciPy and scikit-learn. On the bundled Wine dataset (178 observations), the pooled alcohol–colour-intensity Spearman coefficient is 0.635; the within-cultivar coefficients range from 0.257 to 0.443. The values are descriptive and each group calculation is cross-checked.

The combined Xplora [operational-data case](https://github.com/LeonardLeo/Xplora/actions/runs/47793155076) analyses 17,379 hourly Capital Bikeshare records. It identifies 165 absent slots against an explicitly defined complete-hour grid, and reconciles 731 daily totals. Source: Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository, [DOI 10.24432/C5W894](https://doi.org/10.24432/C5W894), CC BY 4.0. The complete grid is a case-study policy, not a guarantee made by the publisher.

## Documentation

- [API reference and interpretation](docs/api.md)
- [Release checklist](docs/release-checklist.md)
- [Publication procedure](docs/publishing.md)
- [Xplora parent library](https://github.com/LeonardLeo/Xplora)

Full profiling requires in-memory tabular data. Optional streaming CSV token inspection is not a full streaming EDA engine. Supported runtime dependencies are pandas, NumPy and SciPy. Public package release remains subject to final verification.

## Interactive workspace (development)

`report.to_interactive_html('workspace.html')` opens the computed results in an offline analytical workspace. Search column profiles, switch between distribution counts and shares, inspect correlation matrices, compare subgroups and examine principal component weights. If you configure a target or time column in Python, the corresponding sections let you filter feature associations, inspect elapsed-time lags and select seasonal phase summaries. The missingness matrix shows aggregate patterns rather than individual records.

`to_html()` produces the static report. Display controls do not recalculate statistics or expand the analytical sample. The browser suite checks interaction, export, responsive layouts and offline operation at widths of 320, 390, 768 and 1440 pixels.

See [interactive reporting guide](docs/interactive.md) for display controls, limits and export semantics.

## Licence and citation

The original project software and documentation are available under [Apache 2.0](LICENSE). Third-party datasets and dependencies retain their own terms. See [NOTICE](NOTICE) for attribution and [CITATION.cff](CITATION.cff) for citation details. Version 0.1.0 remains unreleased.
