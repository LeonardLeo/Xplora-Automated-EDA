import pandas as pd
from xplora_eda import analyse


def test_evidence_paths_resolve_and_no_values_exposed():
    data=pd.DataFrame({"account_id":[f"private-{i}" for i in range(60)],
                       "outcome":[0,1]*30,"copy":[0,1]*30,
                       "reading":[None]*30+[5.]*30,"site":["a"]*30+["b"]*30})
    report=analyse(data,target="outcome",task="classification",missing_investigation=True,
                   identifier_columns=("account_id","copy"))
    r=report.to_dict()
    findings=r["investigation_findings"]["findings"]
    assert {"missingness_association","identifier_candidate","exact_observed_target_copy"}<=set(x["code"] for x in findings)
    assert len({f["id"] for f in findings})==len(findings)
    for f in findings:
        obj=r
        for part in f["evidence_path"].split("/")[1:]:
            obj=obj[int(part)] if isinstance(obj,list) else obj[part]
        assert obj is not None
    assert "private-0" not in report.to_json()
    assert "Evidence-linked investigation suggestions" in report.to_html()
    assert "Advanced diagnostics" in report.to_html()
