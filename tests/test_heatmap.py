import pandas as pd
from xplora_eda import analyse


def test_heatmap_has_values_support_and_escaped_labels():
    report = analyse(pd.DataFrame({"a<script>": [1.,2.,3.,4.], "b": [4.,3.,2.,1.]}))
    html = report.to_html()
    assert "Pearson correlation heatmap" in html
    assert "Spearman correlation heatmap" in html
    assert "-1.00" in html and "4 pairs" in html
    assert "a&lt;script&gt;" in html and "<script>" not in html
    assert 'scope="row"' in html
