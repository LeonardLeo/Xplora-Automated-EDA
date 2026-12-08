# Xplora-Automated-EDA

**Go beyond descriptive statistics.**

Xplora-Automated-EDA is a Python library for investigating tabular datasets. It helps analysts understand how data has been collected, identify unusual patterns, examine relationships and decide which findings deserve further investigation.

It accepts pandas DataFrames and CSV files and produces structured analytical results, JSON exports and interactive HTML reports that can be explored offline. The source data is not modified.

## Interactive workspace preview

The workspace provides a navigable overview, individual field profiles and focused relationship matrices. The captures use an invented 100-row, 202-field stress-test dataset, with 40 missing values concentrated in one field. The test exercises search, pagination, correlation selection, clustering order, CSV export and mobile layouts.

![Development report overview](docs/screenshots/overview-1440.jpg)

[Column profile](docs/screenshots/profile-1440.jpg) · [Correlation matrix](docs/screenshots/relationships-1440.jpg) · [Clustered variables](docs/screenshots/clustered-1440.jpg) · [Mobile view](docs/screenshots/overview-390.jpg)

[Browser verification](https://github.com/LeonardLeo/Xplora-Automated-EDA/actions/runs/48045173429) · [Development branch](https://github.com/LeonardLeo/Xplora-Automated-EDA/tree/portfolio/csv-profiling)

The library is still in development and has not been released.

## Analytical capabilities

| Area | Diagnostics |
| --- | --- |
| Data profiling | Data types, semantic type suggestions, missingness, duplicates, quantiles and distributions |
| Statistical relationships | Pearson and Spearman correlations, mixed-type and target associations, stratified relationships |
| Data quality | Missingness patterns, nonfinite values, identifier candidates and potential target copies |
| Distribution analysis | Robust skewness, density-peak screening and optional missingness confidence intervals |
| Multivariate analysis | PCA, robust distance and covariance-based anomaly screening |
| Time series | Timestamp coverage, grouped series, lag relationships, trends and seasonal summaries |
| Investigation | Evidence-linked recommendations with support, thresholds and interpretation limits |

## Interactive exploration

The reporting workspace includes searchable field profiles, paginated results, selectable table columns, focused correlation matrices, clustering-based variable ordering and subgroup comparison. Large reports can be explored section by section rather than through a single long page.

```python
from xplora_eda import analyse

report = analyse(
    data,
    missing_investigation=True,
    subgroup_column="region",
    subgroup_fields=("amount",),
    shape_columns=("amount",),
)

report.to_interactive_html("investigation.html")
report.to_json("investigation.json")
```

Here, `data` is a pandas DataFrame with a region and numeric amount column. The report describes observed patterns and their limitations without automatically applying corrective transformations.

## Practical verification

On the 178-observation Wine dataset, the pooled alcohol–colour intensity Spearman coefficient is approximately 0.635, whereas the within-cultivar coefficients range from 0.257 to 0.443. This illustrates why pooled relationships benefit from subgroup investigation.

The reporting workspace has also been tested with generated fixtures containing 1,000 columns, 19,900 computed relationship pairs and a 500-group presentation fixture. The latter tests display scalability, not the analytical group limit.

## Project status

The library is under active development and has not been released as a package. Its current implementation and technical guides are available on the development branch.

- [Current implementation and full README](https://github.com/LeonardLeo/Xplora-Automated-EDA/tree/portfolio/csv-profiling)
- [API reference](https://github.com/LeonardLeo/Xplora-Automated-EDA/blob/portfolio/csv-profiling/docs/api.md)
- [Interactive reporting guide](https://github.com/LeonardLeo/Xplora-Automated-EDA/blob/portfolio/csv-profiling/docs/interactive.md)
- [Numerical verification](https://github.com/LeonardLeo/Xplora-Automated-EDA/actions/runs/47792527970)
- [Interactive report verification and screenshots](https://github.com/LeonardLeo/Xplora-Automated-EDA/actions/runs/47852089202)

The library also serves as the investigation engine for [Xplora](https://github.com/LeonardLeo/Xplora), the wider auditable data-readiness framework. Statistical associations and flagged observations are investigative evidence, not proof of causation or automatic grounds for removing data.

Developed by [Leonard Onyiriuba](https://github.com/LeonardLeo).
