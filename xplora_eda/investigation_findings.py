"""Bounded evidence-linked investigation suggestions, not data-quality verdicts."""
import hashlib
import json


def investigation_findings(*,missingness,identifiers,shapes,stratified):
    items=[]
    def add(code,columns,path,evidence,recommendation):
        identity=json.dumps([code,columns,path],ensure_ascii=False,separators=(",",":"))
        items.append({"id":hashlib.sha256(identity.encode()).hexdigest()[:20],
                      "code":code,"columns":list(columns),"evidence_path":path,
                      "evidence":evidence,"recommendation":recommendation})
    if missingness:
        for i,field in enumerate(missingness["fields"]):
            for j,association in enumerate(field["observed_associations"]):
                if association["coefficient"]>=.8:
                    add("missingness_association",[field["column"],association["column"]],
                        f"/missing_investigation/fields/{i}/observed_associations/{j}",
                        {k:association[k] for k in ("method","coefficient","missing_group_rows","observed_group_rows")},
                        "Investigate collection differences between the observed groups before choosing a treatment. Association alone does not establish the missingness mechanism.")
                    break
    if identifiers:
        for i,field in enumerate(identifiers["fields"]):
            if field["identifier_signals"]:
                add("identifier_candidate",[field["column"]],f"/identifier_screening/fields/{i}",
                    {"signals":field["identifier_signals"],"observed_rows":field["observed_rows"],"distinct_fraction":field["distinct_fraction"]},
                    "Check the field's semantic role and whether it should be preserved as a key, not treated as a measured quantity.")
            copy=field["target_copy"]
            if copy and copy["exact_on_observed_pairs"]:
                add("exact_observed_target_copy",[field["column"]],f"/identifier_screening/fields/{i}/target_copy",
                    {"paired_rows":copy["paired_rows"],"coverage":copy["coverage"]},
                    "Confirm whether this field is available independently at prediction time; equality on observed pairs is not proof of leakage.")
    if shapes:
        for i,field in enumerate(shapes["columns"]):
            if field["persistent_multiple_peaks"]:
                add("multiple_density_peaks",[field["column"]],f"/distribution_shape/columns/{i}",
                    {"finite_sample_rows":field["finite_sample_rows"],"bandwidth_checks":field["bandwidth_checks"]},
                    "Investigate whether collection regimes or subgroups explain the peaks. Density estimates are exploratory and bandwidth-sensitive.")
    for i,entry in enumerate(stratified):
        if entry["opposite_direction_groups"]:
            add("within_group_direction_difference",[entry["left"],entry["right"],entry["group_column"]],
                f"/stratified_relationships/{i}",{"pooled":entry["pooled"],"opposite_direction_groups":entry["opposite_direction_groups"],"covered_rows":entry["covered_rows"]},
                "Inspect within-group relationships and group composition before interpreting the pooled coefficient. No causal conclusion is implied.")
    return {"findings":items[:100],"total_findings":len(items),
            "thresholds":{"missingness_association_coefficient":.8,"maximum_reported_findings":100},
            "scope":"Suggestions link to observed diagnostic evidence. They are not ranked risk scores, statistical significance tests or automatic corrective actions."}
