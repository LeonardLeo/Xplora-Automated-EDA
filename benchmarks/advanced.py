"""Benchmark enabled multivariate and grouped temporal diagnostics."""
import json
from pathlib import Path
from time import perf_counter
import tracemalloc
import numpy as np
import pandas as pd
from xplora_eda import analyse


def main():
    rng = np.random.default_rng(42)
    n = 50_000
    data = pd.DataFrame(rng.normal(size=(n, 20)), columns=[f"x{i}" for i in range(20)])
    data["station"] = np.repeat(np.arange(10).astype(str), n//10)
    data["timestamp"] = np.tile(pd.date_range("2024-01-01", periods=n//10, freq="h"), 10)
    data["x0"] += 2*np.sin(np.arange(n)*2*np.pi/24)
    data.loc[::17, "x1"] = np.nan
    before = data.copy(deep=True)
    tracemalloc.start()
    start = perf_counter()
    report = analyse(data, pca_components=5, covariance_threshold=4.,
                     max_relationship_rows=10_000, max_correlation_columns=5,
                     group_column="station", time_column="timestamp", frequency="1h",
                     max_time_groups=3, max_lags=1, seasonal_lags=(24,), trend=True,
                     max_trend_points=200)
    output = report.to_dict()
    html = report.to_html()
    elapsed = perf_counter()-start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    pd.testing.assert_frame_equal(data, before)
    assert len(output["pca"]["components"]) == 5
    assert output["temporal"]["groups_analysed"] == 3
    assert output["covariance_screening"]["reference_rows"] > 0
    result = {"source": "Seeded generated data, not operational measurements",
              "rows": n, "columns": len(data.columns),
              "relationship_rows": output["relationship_rows"],
              "pca_complete_rows": output["pca"]["complete_rows"],
              "temporal_rows": output["temporal"]["rows_analysed"],
              "elapsed_seconds": round(elapsed, 3),
              "traced_python_peak_bytes": peak, "html_bytes": len(html.encode()),
              "note": "Single run, Python-traced memory excludes some native allocations and input construction; not a performance guarantee."}
    path = Path("results/advanced-benchmark.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
