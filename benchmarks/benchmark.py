"""Run real bundled datasets and generated stress cases; record measurements, not guarantees."""
import json
from pathlib import Path
from time import perf_counter
import tracemalloc
import platform

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, load_iris
from xplora_eda import analyse


def run():
    rng = np.random.default_rng(42)
    wide = pd.DataFrame(rng.normal(size=(100_000, 20)), columns=[f"x{i}" for i in range(20)])
    wide.loc[::7, "x0"] = np.nan
    wide["label"] = rng.choice(["a", "b", "c"], len(wide))
    iris = load_iris(as_frame=True).frame
    diabetes = load_diabetes(as_frame=True).frame
    cases = [
        ("sklearn_iris", iris, "target", "classification", "Bundled scikit-learn Iris dataset"),
        ("sklearn_diabetes", diabetes, "target", "regression", "Bundled scikit-learn diabetes dataset"),
        ("generated_stress", wide, "label", "classification", "Seeded generated data; not real observations"),
    ]
    measurements = []
    for name, frame, target, task, source in cases:
        before = frame.copy(deep=True)
        tracemalloc.start()
        start = perf_counter()
        report = analyse(frame, target=target, task=task, max_relationship_rows=10_000)
        payload = report.to_json()
        html = report.to_html()
        seconds = perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        pd.testing.assert_frame_equal(frame, before)
        summary = json.loads(payload)
        assert summary["rows"] == len(frame)
        assert summary["columns"] == len(frame.columns)
        assert "Xplora-Automated EDA" in html
        measurements.append({"case": name, "source": source, "rows": len(frame),
                             "columns": len(frame.columns), "relationship_rows": summary["relationship_rows"],
                             "elapsed_seconds": round(seconds, 3),
                             "traced_python_peak_bytes": peak, "json_bytes": len(payload.encode()),
                             "html_bytes": len(html.encode())})
    result = {"python": platform.python_version(), "pandas": pd.__version__,
              "numpy": np.__version__, "measurements": measurements,
              "note": "Single hosted-run measurements; tracemalloc excludes some native allocations and input construction."}
    Path("results").mkdir(exist_ok=True)
    Path("results/benchmark.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    run()
