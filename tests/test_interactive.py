import json
import pandas as pd
from xplora_eda import analyse
from xplora_eda.interactive import Parser,_script_json

def test_interactive_export_preserves_analysis(tmp_path):
    frame=pd.DataFrame({"<script>alert(1)</script>":[1.,2.,3.],"b":[3.,2.,1.]})
    r=analyse(frame)
    before=r.to_dict()
    path=tmp_path/"interactive.html"
    html=r.to_interactive_html(path)
    assert path.read_text(encoding="utf-8")==html
    parsed=Parser(html)
    # Script payload is encoded, not executable field content.
    payload=next(n for n in parsed.root.descendants("script") if n.attrs.get("id")=="report-data")
    decoded=json.loads("".join(payload.children))
    complete=next(n for n in parsed.root.descendants("script") if n.attrs.get("id")=="complete-report")
    assert json.loads("".join(complete.children))==before
    assert "summary" not in decoded
    assert r.to_dict()==before
    assert "<script>alert(1)</script>" not in html
    assert "<noscript>" in html

def test_script_safe_json():
    assert "</script>" not in _script_json({"x":"</script>"})


def test_missingness_widget_matches_report():
    report = analyse(pd.DataFrame({"a": [1., None, None, 4.], "b": [None, 2., None, 4.]}))
    parsed = Parser(report.to_interactive_html())
    payload = next(n for n in parsed.root.descendants("script") if n.attrs.get("id") == "report-data")
    widgets = json.loads("".join(payload.children))["widgets"]
    matrix = next(w for w in widgets if w["kind"] == "missing-patterns")
    assert matrix["data"] == report.to_dict()["missingness"]
    assert matrix["data"]["sample_rows"] == 4


def test_pca_widget_preserves_computed_weights():
    from xplora_eda.multivariate import principal_components
    from xplora_eda.interactive import render_workspace
    frame = pd.DataFrame({"a": [1., 2., 3., 4.], "b": [2., 4., 6., 8.]})
    pca = principal_components(frame, ["a", "b"])
    static = '<html><head><style></style></head><body><main><section><h2>Principal components</h2><p>Results</p></section></main></body></html>'
    html = render_workspace(static, title="EDA", subtitle="Test", metrics=[], summary={"pca": pca})
    parsed = Parser(html)
    payload = next(n for n in parsed.root.descendants("script") if n.attrs.get("id") == "report-data")
    widget = next(w for w in json.loads("".join(payload.children))["widgets"] if w["kind"] == "pca-explorer")
    assert widget["data"] == pca
    assert abs(widget["data"]["components"][0]["explained_variance_fraction"] - 1.) < 1e-9
