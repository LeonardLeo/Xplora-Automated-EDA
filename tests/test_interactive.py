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
