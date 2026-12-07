# Xplora-Automated EDA

Xplora-Automated EDA is the exploratory data analysis component of Xplora, a broader Python library for working with data. It can be used on its own when a project needs a first look at a dataset: missing values, repeated records, distributions, relationships between variables and the target column.

Pass a Pandas DataFrame or a CSV path to `analyse()`. It returns a report that can be inspected in Python, saved as JSON or opened as an HTML file. The analysis is performed locally; no data is sent to a web service.

## Installation and usage

The standalone package uses the `xplora_eda` import namespace. This keeps it separate from the main Xplora library.

From the repository root, using Python 3.10 or later:

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

```python
import pandas as pd
from xplora_eda import analyse

data = pd.read_csv("examples/example.csv")
report = analyse(data, target="sales")
print(report.to_dict()["fields"]["sales"])
report.to_json("profile.json")
report.to_html("profile.html")
```

Or use the command line:

```bash
xplora-eda examples/example.csv --target sales --output results
```

## What the report contains

The self-contained HTML report has navigable sections, expandable column profiles, distribution bars, missingness charts and rule-based suggested checks. No external JavaScript or web service is required. The report covers row and column counts, missing values, repeated rows, column types, distinct counts, constant fields, numeric summaries, non-finite values, IQR outlier flags, high-cardinality categorical fields, explicitly typed datetime ranges, Pearson and Spearman correlations, and an optional target overview.

The numeric summary excludes infinite values from distribution statistics while counting them separately from missing values. Histograms count finite values in 12 equal-width bins, or a single bin for a constant field. Suggested checks are deterministic explanations attached to screening flags, not automatic decisions. Outlier flags use the conventional 1.5-IQR rule where the interquartile range is positive. They are suggestions for investigation rather than instructions to remove observations.

Correlations use finite, pairwise complete observations. The report includes the number of paired rows used for each coefficient. Constant numeric fields do not have a defined correlation. The first 30 eligible numeric fields are compared by default to limit computation on wide datasets; this is configurable. Target correlations are reported separately for numeric targets. For categorical targets, the report includes the largest class share and smallest class count. Set `task="classification"` when the class labels are encoded as numbers, so the tool treats them as categories rather than a continuous outcome. Target relationships use Spearman correlation for two numeric variables, bias-corrected Cramér's V for two categorical variables, and eta squared for a numeric variable grouped by a category. Each records its paired sample size. High-cardinality categorical comparisons are skipped; weak expected cell counts are flagged. These scores are descriptive, not interchangeable measures of causal influence.

Missingness patterns record which selected fields are missing together. The report uses a deterministic sample of at most 50,000 rows for relationship calculations, while column summaries describe all input rows. The sample size, column limit and skipped comparisons are disclosed. This is not a streaming reader: the input must still fit in memory.

## API options

| Option | Default | Purpose |
| --- | --- | --- |
| target | None | Optional target column |
| separator | comma | CSV field delimiter |
| top | 5 | Number of leading category frequencies |
| include_values | False | Include category labels in the JSON report |
| max_correlation_columns | 30 | Bound the number of numeric fields compared |
| min_pairs | 3 | Minimum complete pairs for a correlation |
| methods | Pearson, Spearman | Correlation methods |
| task | None | Explicit analysis context, including numeric class labels |
| max_relationship_rows | 50000 | Maximum sample size for relationship diagnostics |
| max_category_levels | 30 | Bound category association table size |
| random_state | 42 | Reproducible relationship sampling |
| max_input_rows | 2000000 | Reject inputs beyond the row budget |
| max_input_cells | 20000000 | Reject inputs beyond the cell budget |

Category labels are omitted by default, but aggregates and column names may still be sensitive. Review reports before sharing. The tool neither edits the source data nor automatically removes rows or imputes values.

## Scope and limitations

The current API accepts DataFrames and uncompressed CSV files. A string column containing dates is not automatically converted to datetime because ambiguous date formats need explicit interpretation. Nested objects are rejected. CSV files are checked for inconsistent record widths before loading; quoted multiline fields are supported. DataFrames must fit in memory. Row and cell budgets are safeguards, not guarantees of memory use, since string lengths and native allocations vary. The library does not yet provide a network API, model-based feature importance, full streaming EDA or automatic data cleaning.

The included example is invented to demonstrate usage. Automated tests cover empty data, missing values, infinities, nullable types, invalid input, category privacy, target imbalance, date ranges, outliers, pairwise support, exports and preservation of the input.

## Benchmarking

The benchmark uses the Iris and diabetes datasets bundled with scikit-learn and a seeded generated 100,000-row stress case. It checks that inputs are unchanged and reports elapsed time, Python-traced peak allocations and output sizes. No row-level dataset is redistributed. To run it, install `scikit-learn==1.5.2` in the development environment and execute `python benchmarks/benchmark.py`. These are machine-specific measurements, not performance guarantees.

## Time-series and multivariate screening

Pass an explicitly parsed datetime column and a fixed elapsed interval, for example:

```python
data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
report = analyse(data, time_column="timestamp", frequency="1h",
                 max_lags=3, anomaly_threshold=3.5)
```

The temporal diagnostics count missing and duplicate timestamps, identify unsorted input, report long and off-grid intervals, and compute correlations at exact elapsed-time lags. Repeated timestamps suppress lag analysis instead of silently aggregating separate series. By default this is a single-series diagnostic; grouped series can be analysed explicitly. It is not a seasonal decomposition, forecasting model or calendar-frequency analysis.

Optional multivariate screening uses root-mean-square median-absolute-deviation-scaled distance on complete rows in the relationship sample, excluding the target. It skips columns with zero MAD or insufficient finite values, reports coverage, and returns aggregate counts rather than row identifiers. The threshold is a configurable heuristic, not a probability or a calibrated anomaly detector; it does not model covariance.

## Large CSV inspection

```python
from xplora_eda import inspect_csv

overview = inspect_csv("large.csv", missing_tokens=("", "NA"))
```

This separate scanner reads logical CSV records one at a time, counting missing tokens, finite numeric tokens, nonfinite numeric tokens and other values for each column. It rejects malformed record widths and duplicate headers. It does not retain rows or infer semantic types; for example, an identifier containing digits can parse as a number. Memory depends on the widest parsed record and the number of columns. Field-length limits are checked after parsing, and Python's CSV parser may impose a smaller field limit. Full distribution, duplicate and correlation diagnostics still require the in-memory API.

## Semantic type suggestions and covariance-aware screening

Each field receives a conservative type suggestion, with the number of observed and sampled values and a reason. Recognised patterns include leading-zero identifiers, numeric text, boolean text, strict ISO dates and possible free text. These are heuristics, not schema inference guarantees. No values are converted. CSV parsing by pandas can already remove leading zeros; use a DataFrame loaded with explicit string dtypes when those values matter.

Enable `covariance_threshold=4.0` to screen up to 30 numeric non-target columns in the relationship sample. The method estimates covariance from complete rows whose marginal MAD-scaled scores lie within 4.5, adds ridge regularisation and measures distance in that covariance geometry. It reports coverage and aggregate flags, not raw rows or probabilities. It is an exploratory in-sample heuristic, not a validated anomaly classifier; correlated departures may be detected even when individual values are not extreme.

### Grouped time series

```python
report = analyse(data, time_column="timestamp", group_column="station",
                 frequency="1h", max_lags=3, seasonal_lags=(24, 168),
                 max_time_groups=20)
```

The engine examines the largest groups independently, so simultaneous readings from separate stations do not count as duplicate timestamps. Missing group keys are excluded and counted; group values are hidden unless explicitly requested. The limit applies to the number of groups analysed, and the report discloses covered rows. Candidate seasonal lags are exact elapsed-time correlations at user-selected multiples of the fixed frequency; they can reveal recurring relationships but do not prove seasonality or distinguish it from trend. Lags never bridge missing intervals by row position.

## Report verification

The Python 3.11 workflow runs Chromium checks against an actual generated report at desktop (1440 px) and mobile (390 px) widths. It checks the section navigation, keyboard expansion, page overflow, escaped input, absence of external network requests and script errors, and saves screenshots as workflow artifacts. These checks are not a comprehensive accessibility audit.

### Robust trends and seasonal phase summaries

```python
report = analyse(data, time_column="timestamp", frequency="1h",
                 trend=True, seasonal_lags=(24, 168), max_trend_points=500)
```

The optional Theil–Sen trend estimates change per elapsed step, rather than per row, using at most the configured number of deterministically sampled finite observations. On a fixed aligned grid, residuals after detrending are summarised by seasonal phase. Each phase must have at least two observations before the profile is reported. The phase medians and in-sample residual variation reduction describe the supplied series; they are not a forecasting model, a formal seasonality test or evidence of out-of-sample predictability. Phase periods are limited to 1,000 steps, and duplicate timestamps suppress lag and trend analysis. Grouped time-series analysis applies these rules independently.

## API reference

See [the API reference](docs/api.md) for the complete option list, returned report structure, interpretation notes and a grouped time-series example. The Python 3.11 workflow also builds a source distribution and wheel, checks package metadata and installs the wheel in a clean virtual environment. Development artifacts are not published to PyPI.

## Multivariate exploration

Set `pca_components=5` to request standardised principal component analysis on complete finite observations in the relationship sample. The analysis excludes the declared target and group identifier and uses at most 30 eligible numeric fields. It reports explained variance, cumulative variance and eigenvector weights, omitting row scores. Constant fields in the complete-case subset are excluded. Repeated eigenvalues can produce different equally valid directions. PCA describes variation in this sample; it does not establish feature importance for a prediction task.

The advanced benchmark enables PCA, covariance screening and grouped time-series trend diagnostics on 50,000 generated rows, with explicit column, relationship, group and trend-point limits. It records covered rows, elapsed time and Python-traced memory. The cross-platform workflow checks the test suite and CLI on Windows and macOS with Python 3.11.

The HTML report includes expandable Pearson and Spearman heatmaps with signed coefficients, paired counts, descriptive colour keys and keyboard-scrollable tables. They show up to 15 selected fields; the full pairwise table remains available. No JavaScript or remote assets are required.

## Release checks

The real-data integration workflow uses bundled scikit-learn datasets; no dataset records are included in the repository. Dependency checks resolve the package's runtime requirements in an isolated environment and audit that resolved set against known advisories. An audit is a point-in-time check, not a guarantee of security. A public distribution licence and dependency licence review are required before release.

## Release validation

Reference checks compare reported correlations with SciPy and PCA variance fractions with scikit-learn on the Wine dataset. A separate compatibility workflow exercises older supported dependencies. Browser checks include automated WCAG A/AA rule checks with axe-core on expanded report sections. These complement, but do not replace, manual accessibility review. Runtime licence metadata is recorded alongside vulnerability audit artifacts; publication requires reviewing the actual licence notices and selecting the project licence.

## Investigating missingness

Use `analyse(data, missing_investigation=True)` to examine missingness indicators against other missing fields and observed numeric or categorical values. The report includes support counts, co-missing Jaccard and phi coefficients, mixed-type associations and reasons for skipped comparisons. It prioritises the most incomplete fields within a bounded relationship sample; the default requires at least 20 observed candidate values in each missing/observed group. Category labels remain hidden by default. These are descriptive associations, not tests that prove a missingness mechanism or authorise a cleaning decision.

## Conditional exploration

`analyse(data, mixed_columns=("region", "amount", "status"), subgroup_column="region", subgroup_fields=("amount", "status"))` enables bounded mixed-type comparisons and subgroup profiles. The report discloses paired counts, skipped comparisons, group coverage, missingness, and supported numeric quartiles. Group values are hidden by default. These are descriptive diagnostics rather than causal or fairness conclusions.

Optional `shape_columns` (up to 10 numeric fields) explores distribution shape using bounded KDE peak counts at three bandwidths and Bowley skew. `uncertainty_columns` (up to 30 fields) returns Wilson intervals for missing proportions under independent sampling assumptions. Neither is a formal test of population mixtures or missingness mechanisms.

`identifier_columns` selects up to 30 fields for observed uniqueness, identifier-name and leading-zero signals and optional target-copy checks. Pair coverage is reported; Boolean and numeric values are not treated as identical. These are investigation candidates, not proof of leakage or automatic feature deletion.

Stratified numeric relationships compare pooled and within-group Spearman coefficients, with finite-pair coverage, bounded groups and explicit direction-reversal screening. This is descriptive, not a causal adjustment or significance test.

Enabled investigations now generate bounded evidence-linked suggestions, with explicit evidence paths and thresholds. The HTML report uses keyboard-scrollable tables and mobile-friendly summary bars.
