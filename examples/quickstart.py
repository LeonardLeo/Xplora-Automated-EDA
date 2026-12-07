"""Run the README example in a temporary directory or a local checkout."""
from pathlib import Path
import pandas as pd
from xplora_eda import analyse

data = pd.DataFrame({
    "site": ["north"] * 30 + ["south"] * 30,
    "amount": [None] * 30 + [float(i) for i in range(30)],
    "transaction_id": range(60),
})
report = analyse(data, missing_investigation=True,
                 subgroup_column="site", subgroup_fields=("amount",),
                 identifier_columns=("transaction_id",))
summary = report.to_dict()
assert summary["fields"]["amount"]["missing_fraction"] == .5
assert summary["subgroups"]["covered_rows"] == 60
assert summary["investigation_findings"]["findings"]
output = Path("results/quickstart")
output.mkdir(parents=True, exist_ok=True)
report.to_json(output / "analysis.json")
report.to_html(output / "analysis.html")
print("EDA quickstart passed")
