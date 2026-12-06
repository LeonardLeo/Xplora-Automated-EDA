# Automated CSV Data Profiling

Before analysing an unfamiliar dataset, I need to know which fields are available, what is missing, and whether any of the values are unusual. The Python tool reads a CSV and produces a JSON report containing column types, missing values, repeated rows, descriptive statistics and correlations between numeric fields.

The report does not modify the input file. A repeated row is counted, rather than deleted, because two identical observations can be legitimate records.

## Running the tool

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python csv_profile.py examples/example.csv --output results/profile.json
```

The example CSV contains invented values for demonstration. Replace its path with an authorised CSV of your own. Use `--separator ";"` for semicolon-delimited data.

Missing values are counted separately from infinite numeric values. Correlation coefficients are calculated from paired non-missing finite observations, requiring at least three pairs; constant columns have no defined Pearson correlation. Correlation does not establish causation.

The [notebook](Automatic%20EDA/AutomaticEDA.ipynb) is retained as an attributed example of DataPrep usage: its Colab link points to [amankharwal/AutomaticEDA](https://github.com/amankharwal/AutomaticEDA). The housing CSV it references is not included. The standalone profiling tool uses a separate implementation; no original housing-data findings are claimed.
