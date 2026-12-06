import pandas as pd
import numpy as np
from xplora_eda import analyse


def test_histogram_counts_finite_values_and_findings():
    report = analyse(pd.DataFrame({"x": [1, 2, 3, 4, 100, np.inf, np.nan]}))
    summary = report.to_dict()
    hist = summary["fields"]["x"]["histogram"]
    assert sum(hist["counts"]) == 5
    assert len(hist["edges"]) == len(hist["counts"]) + 1
    assert {f["code"] for f in summary["findings"]} >= {"iqr_outliers", "nonfinite_values"}
    assert "Suggested checks" in report.to_html()
    assert "Distribution" in report.to_html()


def test_constant_and_empty_histograms():
    report = analyse(pd.DataFrame({"constant": [5., 5., 5.], "missing": [np.nan]*3})).to_dict()
    assert report["fields"]["constant"]["histogram"] == {"edges": [5., 5.], "counts": [3]}
    assert report["fields"]["missing"]["histogram"] == {"edges": [], "counts": []}


def test_report_does_not_leak_labels_by_default():
    frame = pd.DataFrame({"category": ["<script>private</script>", "other", "other"]})
    assert "private" not in analyse(frame).to_html()
    html = analyse(frame, include_values=True).to_html()
    assert "&lt;script&gt;private&lt;/script&gt;" in html
    assert "<script>" not in html
