# Xplora-Automated EDA: API reference

## Input and output

    from xplora_eda import analyse

    report = analyse(data)
    summary = report.to_dict()
    report.to_json("profile.json")
    report.to_html("profile.html")

Pass a pandas DataFrame or an uncompressed UTF-8 CSV path. Column names must be unique nonempty strings. Full EDA requires the input to fit in memory. CSV record widths are validated before loading; explicit DataFrame dtypes are recommended for identifiers and datetimes.

The report contains aggregate column statistics, quality observations, relationships, optional target and time-series diagnostics, and the settings used. Category and group labels are omitted by default. Column names and aggregates may still be sensitive. Exports replace existing files, so choose their destinations carefully.

## Options for analyse()

All options after data are keyword-only.

| Option | Default | Purpose |
| --- | --- | --- |
| target | None | Name of the outcome column |
| task | None | exploration, classification, regression or forecasting |
| separator | comma | CSV delimiter |
| top | 5 | Maximum leading category frequencies |
| include_values | False | Include category and group labels |
| methods | pearson, spearman | Numeric correlation methods |
| min_pairs | 3 | Minimum paired observations for relationships |
| max_correlation_columns | 30 | Bound selected numeric fields; 2–200 |
| max_relationship_rows | 50000 | Deterministic relationship sample limit |
| max_category_levels | 30 | Bound categorical association tables; 2–100 |
| random_state | 42 | Relationship and semantic sampling seed |
| max_input_rows | 2000000 | Input row budget |
| max_input_cells | 20000000 | Input cell budget |
| semantic_sample_size | 1000 | Nonmissing type-suggestion sample limit, up to 10000 |
| anomaly_threshold | None | Enable MAD-scaled multivariate distance |
| covariance_threshold | None | Enable regularised covariance-aware screening |
| time_column | None | Explicit datetime column |
| frequency | None | Positive fixed elapsed interval such as 1h |
| max_lags | 3 | Number of consecutive lag steps; 1–24 |
| group_column | None | Group identifier for independent series |
| max_time_groups | 20 | Largest groups examined; 1–100 |
| seasonal_lags | empty tuple | At most 12 additional candidate lags, up to 10000 |
| trend | False | Optional bounded Theil–Sen trend and residual phase diagnostics |
| max_trend_points | 500 | Points used for trend fitting; 3–1000 |
| pca_components | None | Optional standardised complete-case PCA; 1–30 components |
| missing_investigation | False | Explore associations between missingness indicators and other fields |
| missing_min_group_rows | 20 | Minimum observed candidate values in each missing/observed group |
| missing_max_fields | 10 | Maximum sampled missing fields investigated; 1–30 |
| missing_max_candidates | 20 | Maximum candidate comparisons per field; 1–50 |

Numeric summaries describe all rows. Relationships use the configured deterministic sample, pairwise finite observations and disclosed sample counts. Time-series diagnostics operate on selected numeric fields across full selected groups; they are not computed from the relationship sample. Trend phase periods are capped at 1000 when trend is enabled.

## Interpret the diagnostics

- Missing values and infinities are counted separately. IQR flags are screening observations, not deletion rules.
- Semantic types are suggestions; the input is not recast.
- Pearson and Spearman measure different forms of numeric association. Mixed-type associations use Cramér's V or eta squared; these scores are not causal estimates.
- Target diagnostics treat numeric class labels as categories when task is classification.
- MAD-based distance ignores covariance. The covariance method uses regularised estimates from a trimmed complete-case reference within the same sample. Both are exploratory heuristics, not production detectors or error probabilities.
- Exact elapsed-time lag relationships do not bridge gaps by row position. Repeated timestamps suppress lag and trend calculations for that series. Trend slopes describe change per step, and phase summaries require at least two observations per phase. In-sample phase variation reduction is not a formal seasonality test.
- Computational limits do not guarantee memory usage. String lengths, native allocations, time-series group sizes and optional operations affect cost.

## Streaming CSV token audit

    from xplora_eda import inspect_csv
    overview = inspect_csv("large.csv", missing_tokens=("", "NA"))

Options: separator (comma), max_columns (1000), max_field_chars (1000000), missing_tokens (tuple containing the empty string).

This counts logical rows and literal missing tokens, finite numeric tokens, nonfinite numeric tokens and other values. It does not compute full-table distributions, distinct counts or correlations. The CSV parser may reject long fields before the configured length check.

## Command line

    xplora-eda examples/example.csv --target sales --output results

The CLI exposes target, task, separator, max-relationship-rows, include-values and output. Use the Python API for the full set of optional diagnostics.

## Example: grouped operational data

    import pandas as pd
    from xplora_eda import analyse

    data = pd.DataFrame({
        "station": ["a"]*8 + ["b"]*8,
        "time": list(pd.date_range("2025-01-01", periods=8, freq="h"))*2,
        "energy": [10, 12, 10, 12, 11, 13, 11, 13]*2,
    })
    report = analyse(data, time_column="time", group_column="station",
                     frequency="1h", trend=True, seasonal_lags=(2,))
    report.to_html("stations.html")

The invented data illustrates independent series, a two-step recurring pattern and explicit trend settings. It is not evidence of real network behaviour.

### Missingness investigation

The optional investigation prioritises missing fields by missing count in the relationship sample. Co-missing Jaccard and phi coefficients describe overlap and association; observed-variable comparisons use mixed-type descriptive association measures. Group support, skipped comparisons and limits are reported. These findings do not identify the mechanism of missingness or justify a treatment by themselves.

### Conditional and mixed-type exploration

`mixed_columns` (default `()`) selects 2–30 eligible fields for pairwise mixed-type associations. `subgroup_column` and `subgroup_fields` (default `None` and `()`) request descriptive profiles by observed group, up to 30 selected fields. `subgroup_min_rows` (20) sets group and finite numeric support; `subgroup_max_groups` (20, maximum 50) limits the largest reported groups. All use the relationship sample. Labels remain hidden unless explicitly enabled. Small-group suppression is not anonymisation. Different association measures are not interchangeable, and group profiles cannot establish causation or fairness.

### Distribution shape and uncertainty

`shape_columns=()` selects up to 10 numeric fields; `shape_max_points=2000` bounds finite KDE samples (30–5000). Three Scott bandwidth multipliers and a 256-point grid produce descriptive peak counts; low variation suppresses the diagnostic. `uncertainty_columns=()` selects up to 30 fields for Wilson intervals on full-input missingness fractions; `uncertainty_confidence=.95` is configurable from .5 to .999. Intervals require independent Bernoulli sampling and are not adjusted for clustering or multiplicity.

`identifier_columns=()` selects up to 30 eligible fields for full-input identifier and target-copy screening; `identifier_min_rows=20` bounds minimum support. No values or raw identifiers are exported.

`stratified_pairs=()` selects up to ten numeric field pairs; `stratified_group=None` selects the grouping column, `stratified_min_pairs=20` and `stratified_max_groups=20` control support and coverage. Pooled associations use pairs with known group. Group labels are hidden unless requested. A reversal is a screening observation, not proof of confounding.

`investigation_findings` contains bounded evidence-linked suggestions derived from enabled diagnostics: supported strong missingness association, identifier signals, exact observed target copies, persistent KDE peaks and opposite-direction groups. Each suggestion includes a JSON evidence path, supporting values and explicit limitations. These are deterministic screening rules, not risk scores or automatic treatments. The report includes keyboard-scrollable tables and advanced-section navigation.
