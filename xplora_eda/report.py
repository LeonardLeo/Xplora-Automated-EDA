"""Standalone HTML report with escaped content and no external assets."""
from html import escape
import math
import json


def text(value):
    return escape(str(value), quote=True)


def number(value):
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.4g}"
    return text(value)


def share(value):
    return "N/A" if value is None else f"{value:.1%}"


def _bars(values, *, abbreviate=False):
    if not values:
        return '<p class="muted">No observations to display.</p>'
    rows = []
    for label, fraction, displayed in values:
        width = 0 if fraction is None else max(0, min(100, fraction * 100))
        visible = label if not abbreviate or len(str(label)) <= 55 else str(label)[:38]+"…"+str(label)[-12:]
        rows.append(f'<div class="bar-row"><span title="{text(label)}" aria-label="{text(label)}">{text(visible)}</span>'
                    f'<div class="track"><div class="bar" style="width:{width:.3f}%"></div></div>'
                    f'<strong>{text(displayed)}</strong></div>')
    return "".join(rows)


def _table(headers, rows):
    if not rows:
        return '<p class="muted">No eligible results.</p>'
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="{text("Table: "+", ".join(headers))}"><table style="min-width:{max(240, len(headers)*108)}px"><thead><tr>' +
            "".join(f"<th scope='col'>{text(v)}</th>" for v in headers) +
            "</tr></thead><tbody>" +
            "".join("<tr>" + "".join(f"<td>{text(v)}</td>" for v in row) + "</tr>" for row in rows) +
            "</tbody></table></div>")


def _profile(name, info):
    rows = [(k.replace("_", " "), number(v)) for k, v in info.get("numeric", {}).items()]
    numeric = _table(["Statistic", "Value"], rows) if rows else ""
    histogram = info.get("histogram")
    distribution = ""
    if histogram and histogram["counts"]:
        counts = histogram["counts"]
        edges = histogram["edges"]
        distribution = '<h4>Distribution</h4>' + _bars([
            (f"{number(edges[i])} to {number(edges[i+1])}", count / max(counts) if max(counts) else 0, number(count))
            for i, count in enumerate(counts)
        ]) + '<p class="muted">Bar lengths are relative to the largest bin; labels show the bin bounds and counts.</p>'
    elif info.get("top_counts"):
        counts = info["top_counts"]
        labels = [v["value"] for v in info.get("top_values", [])]
        distribution = '<h4>Leading category frequencies</h4>' + _bars([
            (labels[i] if i < len(labels) else f"Category {i+1}",
             c / max(counts), number(c)) for i, c in enumerate(counts)])
    dates = ""
    if "date_range" in info:
        dates = _table(["Earliest", "Latest"], [(info["date_range"]["min"], info["date_range"]["max"])])
    semantic = info.get("semantic", {})
    suggestion = f'<p class="muted">Type suggestion: {text(semantic.get("suggestion", "N/A"))}. {text(semantic.get("reason", ""))}</p>'
    flags = "".join(f'<span class="tag">{text(v.replace("_"," "))}</span>' for v in info["flags"])
    return (f'<details><summary><span>{text(name)}</span>'
            f'<span class="muted">{text(info["kind"])} · {share(info["missing_fraction"])} missing</span></summary>'
            f'<div class="detail"><p>{flags}</p><p>Distinct non-missing values: <strong>{number(info["distinct"])}</strong></p>'
            f'{suggestion}{numeric}{distribution}{dates}</div></details>')


def _heatmaps(summary):
    fields = summary["correlation_columns"][:15]
    if len(fields) < 2:
        return ""
    sections = []
    for method in summary["settings"]["methods"]:
        pairs = {}
        for item in summary["correlations"]:
            if item["method"] == method:
                pairs[(item["left"], item["right"])] = item
                pairs[(item["right"], item["left"])] = item
        rows = []
        for left in fields:
            cells = [f'<th scope="row">{text(left)}</th>']
            for right in fields:
                item = pairs.get((left, right))
                if left == right:
                    cells.append('<td class="heat-none" aria-label="Self comparison omitted">—</td>')
                    continue
                if item is None or item["coefficient"] is None:
                    cells.append('<td class="heat-none" aria-label="Undefined association">N/A</td>')
                    continue
                value = max(-1., min(1., item["coefficient"]))
                # Pale backgrounds and dark text ensure the sign is never conveyed by colour alone.
                rgb = (31, 105, 151) if value >= 0 else (180, 83, 9)
                weight = abs(value)*.34
                shade = tuple(round(255*(1-weight)+v*weight) for v in rgb)
                label = f"{left} and {right}: {value:.3f}; {item['paired_rows']} paired rows"
                cells.append(f'<td style="background:rgb{shade}" title="{text(label)}">'
                             f'<strong>{value:+.2f}</strong><small>{number(item["paired_rows"])} pairs</small></td>')
            rows.append("<tr>"+"".join(cells)+"</tr>")
        headers = "".join(f'<th scope="col">{text(name)}</th>' for name in fields)
        sections.append(f'<details><summary>{text(method.title())} correlation heatmap</summary><div class="detail">'
                        '<div class="scroll heat-scroll" tabindex="0" role="region" aria-label="Correlation matrix, scroll horizontally">'
                        f'<table class="heat"><caption>{text(method.title())} coefficients and paired-row counts</caption>'
                        f'<thead><tr><th scope="col">Field</th>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></div></div></details>')
    return ('<p class="muted">Blue: positive; amber: negative. Values and paired counts appear in each cell. '
            f'First {len(fields)} of {len(summary["correlation_columns"])} eligible fields. '
            'Self-comparisons and undefined values are distinguished.</p>'+"".join(sections))


def render_html(s):
    missing = sorted(s["fields"].items(), key=lambda item: item[1]["missing"], reverse=True)[:20]
    missing_bars = _bars([(name, info["missing_fraction"], share(info["missing_fraction"])) for name, info in missing], abbreviate=True)
    if any(len(name)>55 for name,_ in missing):
        missing_bars += '<p class="muted">Long field names are abbreviated here; full names appear in Column profiles.</p>'
    warnings = "".join(f"<li>{text(w)}</li>" for w in s["warnings"])
    findings = "".join(f'<div class="finding"><strong>{text(f["column"])}</strong> '
                       f'<span class="tag">{text(f["code"].replace("_"," "))}</span>'
                       f'<p>{text(f["recommendation"])}</p></div>' for f in s.get("findings", []))
    profiles = "".join(_profile(name, info) for name, info in s["fields"].items())
    correlations = sorted(s["correlations"], key=lambda p: abs(p["coefficient"] or 0), reverse=True)
    corr_table = _table(["First", "Second", "Method", "Coefficient", "Paired rows"],
                        [(p["left"], p["right"], p["method"], number(p["coefficient"]), number(p["paired_rows"]))
                         for p in correlations])
    patterns = _table(["Missing fields", "Rows"], [(", ".join(p["missing_columns"]) or "None", number(p["rows"]))
                      for p in s["missingness"]["patterns"]])
    target = s.get("target")
    target_html = '<p class="muted">No target supplied.</p>'
    if target is not None:
        target_html = (f'<p><strong>{text(target["name"])}</strong> · {text(target["kind"])} · '
                       f'{number(target["distinct"])} distinct values · {number(target["missing"])} missing</p>'
                       + (f'<p>Largest class share: <strong>{share(target["largest_class_fraction"])}</strong></p>'
                          if "largest_class_fraction" in target else "")
                       + _table(["Feature", "Method", "Coefficient", "Paired rows"],
                                [(p["column"], p["method"], number(p["coefficient"]), number(p["paired_rows"]))
                                 for p in target.get("associations", [])])
                       + '<details><summary>Skipped comparisons</summary><div class="detail">'
                       + _table(["Feature", "Reason"], [(p["column"], p["reason"]) for p in target.get("skipped", [])])
                       + '</div></details>')
    extra = ""
    suggestions=s.get("investigation_findings",{})
    if suggestions.get("findings"):
        extra += '<section id="investigations"><h2>Evidence-linked investigation suggestions</h2><p class="muted">'+text(suggestions["scope"])+'</p>'+_table(["Finding","Fields","Evidence","Suggested investigation"],[(f["code"].replace("_"," "),", ".join(f["columns"]),f["evidence_path"],f["recommendation"]) for f in suggestions["findings"]])+'</section>'
    for key, heading in (("temporal", "Time-series diagnostics"), ("multivariate_screening", "Multivariate screening"), ("covariance_screening", "Covariance-aware screening")):
        if s.get(key) is not None:
            extra += f'<section><h2>{heading}</h2><pre>{text(json.dumps(s[key], indent=2, ensure_ascii=False))}</pre></section>'
    stratified=s.get("stratified_relationships",[])
    if stratified:
        blocks=[]
        for r in stratified:
            rows=[("Pooled",number(r["pooled"]["paired_rows"]),number(r["pooled"]["spearman"]),r["pooled"]["status"])]
            rows += [(g.get("value",g["group"]),number(g["paired_rows"]),number(g["spearman"]),g["status"]) for g in r["groups"]]
            blocks.append(f'<details><summary>{text(r["left"])} and {text(r["right"])} by {text(r["group_column"])}</summary><div class="detail">'+
                          _table(["Scope","Paired rows","Spearman","Status"],rows)+
                          f'<p>{r["covered_rows"]:,} rows in reported groups; {r["opposite_direction_groups"]} opposite-direction groups.</p><p class="muted">'+text(r["interpretation"])+'</p></div></details>')
        extra += '<section><h2>Stratified relationships</h2>'+"".join(blocks)+'</section>'
    identifiers=s.get("identifier_screening")
    if identifiers is not None:
        extra += '<section><h2>Identifier and target-copy screening</h2><p class="muted">'+text(identifiers["interpretation"])+'</p>'+_table(
            ["Field","Observed","Distinct share","Identifier signals","Target-copy share","Pair coverage"],
            [(r["column"],number(r["observed_rows"]),share(r["distinct_fraction"]),", ".join(r["identifier_signals"]) or "None",
              share(r["target_copy"]["equal_fraction"]) if r["target_copy"] else "N/A",
              share(r["target_copy"]["coverage"]) if r["target_copy"] else "N/A") for r in identifiers["fields"]])+'</section>'
    shapes=s.get("distribution_shape")
    if shapes is not None:
        extra += '<section><h2>Distribution shape investigation</h2><p class="muted">Exploratory KDE peak counts across three bandwidths; not a formal multimodality test.</p>'+_table(
            ["Field","Finite sample","Bowley skew","Peak counts","Multiple peaks across bandwidths","Status"],
            [(a["column"],number(a["finite_sample_rows"]),number(a["bowley_skew"]),", ".join(str(b["peak_count"]) for b in a["bandwidth_checks"]) or "N/A",
              number(a["persistent_multiple_peaks"]),a["status"]) for a in shapes["columns"]])+'</section>'
    uncertainty=s.get("missing_uncertainty")
    if uncertainty is not None:
        extra += '<section><h2>Missingness uncertainty</h2><p class="muted">'+text(
            f'{uncertainty["confidence"]:.1%} Wilson intervals. '+uncertainty["interpretation"])+'</p>'+_table(
            ["Field","Missing","Rows","Observed fraction","Interval"],
            [(a["column"],number(a["missing_rows"]),number(a["rows"]),share(a["observed_fraction"]),
              " to ".join(share(x) for x in a["wilson_interval"]) if a["wilson_interval"] is not None else "N/A") for a in uncertainty["fields"]])+'</section>'
    mixed=s.get("mixed_relationships")
    if mixed is not None:
        extra += '<section><h2>Mixed-type relationships</h2><p class="muted">'+text(mixed["interpretation"])+'</p>'+_table(
            ["First","Second","Measure","Coefficient","Paired rows"],
            [(a["left"],a["right"],a["method"],number(a["coefficient"]),number(a["paired_rows"])) for a in mixed["associations"]])+f'<p>{len(mixed["skipped"])} comparisons skipped; see JSON for reasons.</p></section>'
    subgroups=s.get("subgroups")
    if subgroups is not None:
        blocks=[]
        for g in subgroups["groups"]:
            blocks.append(f'<details><summary>{text(g.get("value",g["group"]))} · {number(g["rows"])} rows</summary><div class="detail">'+_table(
                ["Field","Missing share","Finite rows","Q1","Median","Q3"],
                [(a["column"],share(a["missing_fraction"]),number(a.get("finite_rows")),number(a.get("q1")),number(a.get("median")),number(a.get("q3"))) for a in g["fields"]])+'</div></details>')
        extra += '<section><h2>Subgroup exploration</h2><p class="muted">'+text(
            f'{subgroups["covered_rows"]:,} of {subgroups["sample_rows"]:,} sampled rows covered. '+subgroups["interpretation"])+'</p>'+("".join(blocks) or "<p>No groups meet the support threshold.</p>")+'</section>'
    investigation = s.get("missing_investigation")
    if investigation is not None:
        blocks = []
        for item in investigation["fields"]:
            associations = _table(["Observed field", "Measure", "Association", "Missing group", "Observed group"],
                                  [(a["column"], a["method"], number(a["coefficient"]),
                                    number(a["missing_group_rows"]), number(a["observed_group_rows"]))
                                   for a in item["observed_associations"]])
            overlap = _table(["Other missing field", "Both missing", "Jaccard", "Phi"],
                             [(a["column"], number(a["both_missing"]), number(a["jaccard"]), number(a["phi"]))
                              for a in item["co_missing"]])
            blocks.append(f'<details><summary>{text(item["column"])} · {share(item["missing_fraction"])} missing</summary>'
                          f'<div class="detail"><h3>Observed-value associations</h3>{associations}'
                          f'<h3>Co-missing fields</h3>{overlap}<p>{len(item["skipped"])} comparisons skipped; see JSON for reasons.</p></div></details>')
        extra += '<section><h2>Missingness investigation</h2><p class="muted">' + text(
            f'{investigation["sample_rows"]:,} sampled rows; {investigation["investigated_fields"]} fields examined. '
            + investigation["interpretation"]) + '</p>' + ("".join(blocks) or "<p>No sampled fields contain missing values.</p>") + '</section>'
    pca = s.get("pca")
    if pca is not None:
        rows = [(str(c["component"]), share(c["explained_variance_fraction"]),
                 share(c["cumulative_fraction"])) for c in pca["components"]]
        chart = _bars([(f"PC {c['component']}", c["explained_variance_fraction"],
                        share(c["explained_variance_fraction"])) for c in pca["components"]])
        extra += '<section><h2>Principal components</h2><p class="muted">' + text(
            f"{pca['complete_rows']:,} complete rows; {pca['status']}.") + '</p>' + chart + _table(
            ["Component", "Explained variance", "Cumulative variance"], rows) + '</section>'
    advanced_link = '<a href="#advanced">Advanced diagnostics</a>' if extra else ""
    settings = text(json.dumps(s["settings"], indent=2, ensure_ascii=False))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Xplora-Automated EDA</title><style>
:root{{color-scheme:light;--ink:#18324a;--muted:#526779;--line:#dae3eb;--paper:#fff;--accent:#176c82}}
*{{box-sizing:border-box}}body{{margin:0;background:#f2f6f9;color:var(--ink);font:15px/1.55 system-ui,sans-serif}}
main{{max-width:1180px;margin:auto;padding:30px 22px 60px}}header{{border-bottom:1px solid var(--line);padding:8px 0 24px}}
h1{{font-size:clamp(26px,4vw,38px);letter-spacing:-.035em;margin:8px 0}}h2{{font-size:22px;margin:0 0 16px}}h4{{margin:18px 0 10px}}
.eyebrow{{font-size:12px;font-weight:700;letter-spacing:.12em;color:var(--accent);text-transform:uppercase}}
.muted{{color:var(--muted)}}nav{{display:flex;gap:16px;flex-wrap:wrap;margin-top:18px}}nav a{{color:var(--accent);text-decoration:underline}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px;margin:24px 0}}
.metric,section{{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:20px}}
.metric strong{{font-size:30px;display:block;line-height:1.2;letter-spacing:-.04em}}section{{margin:18px 0;min-width:0;overflow-wrap:anywhere}}
.bar-row{{display:grid;grid-template-columns:minmax(110px,1.3fr) 3fr minmax(64px,.7fr);gap:12px;align-items:center;margin:10px 0;overflow-wrap:anywhere}}
.bar-row strong{{text-align:right;font-variant-numeric:tabular-nums}}.track{{height:13px;background:#e5edf3;border-radius:4px;overflow:hidden}}
.bar{{height:100%;background:var(--accent);border-radius:4px}}.scroll{{overflow:auto;max-width:100%;min-width:0}}table{{border-collapse:collapse;width:100%;font-size:14px}}
td,th{{border-bottom:1px solid var(--line);text-align:left;padding:10px 12px;vertical-align:top;overflow-wrap:anywhere}}thead{{background:#edf3f7}}th{{white-space:nowrap}}td{{min-width:80px}}
details{{border:1px solid var(--line);border-radius:8px;margin:9px 0;overflow:hidden}}summary{{cursor:pointer;padding:13px 16px;font-weight:600;overflow-wrap:anywhere}}
summary .muted{{display:inline-block;font-weight:400;margin-left:12px;font-size:13px}}.detail{{padding:0 16px 16px;min-width:0;overflow-wrap:anywhere}}
.tag{{display:inline-block;border:1px solid var(--line);border-radius:5px;padding:2px 8px;margin:2px 5px 2px 0;font-size:12px;color:var(--muted)}}
.finding{{border-bottom:1px solid var(--line);padding:10px 0}}.finding p{{margin:4px 0}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}
.heat th,.heat td{{min-width:100px;text-align:center;font-variant-numeric:tabular-nums}}.heat th{{max-width:180px;overflow-wrap:anywhere}}.heat td small{{display:block;font-size:11px}}.heat-none{{background:#edf3f7}}.heat caption{{text-align:left;padding:8px;color:var(--muted)}}a:focus-visible,summary:focus-visible,.scroll:focus-visible{{outline:3px solid #176c82;outline-offset:3px}}footer{{color:var(--muted);font-size:13px;margin-top:25px}}@media(max-width:520px){{main{{padding:14px 10px}}section{{padding:14px}}.bar-row{{grid-template-columns:1fr 72px;gap:6px}}.bar-row>span{{grid-column:1/-1}}.bar-row .track{{grid-column:1}}.bar-row strong{{grid-column:2}}}}
</style></head><body><main><header><div class="eyebrow">Xplora · exploratory analysis</div><h1>Xplora-Automated EDA</h1>
<p class="muted">Dataset profile and descriptive diagnostics. No source data is changed.</p>
<nav aria-label="Report sections"><a href="#quality">Data quality</a><a href="#columns">Columns</a><a href="#relationships">Relationships</a><a href="#target">Target</a>{advanced_link}</nav></header>
<div class="metrics"><div class="metric">Rows<strong>{number(s["rows"])}</strong></div><div class="metric">Columns<strong>{number(s["columns"])}</strong></div>
<div class="metric">Missing cells<strong>{number(s["missing_cells"])}</strong></div><div class="metric">Repeated rows<strong>{number(s["duplicate_rows"])}</strong></div></div>
<section id="quality"><h2>Data quality</h2><ul>{warnings or "<li>No dataset-level flags.</li>"}</ul><h3>Missing values by column</h3>{missing_bars}
<h3>Missingness patterns</h3><p class="muted">Selected fields; {number(s["missingness"]["sample_rows"])} rows examined.</p>{patterns}
<h3>Suggested checks</h3>{findings or '<p class="muted">No configured screening flags were triggered.</p>'}</section>
<section id="columns"><h2>Column profiles</h2><p class="muted">Expand a column to see its statistics.</p>{profiles or '<p>No columns.</p>'}</section>
<section id="relationships"><h2>Numeric relationships</h2><p class="muted">Up to {number(s["relationship_rows"])} sampled rows, using pairwise finite observations. Associations are not causal evidence.</p>{_heatmaps(s)}{corr_table}</section>
<section id="target"><h2>Target overview</h2>{target_html}</section>
<div id="advanced">{extra}</div><section><h2>Analysis settings</h2><pre>{settings}</pre></section>
<footer>Generated locally. Aggregate information, column names and optional category labels may still be sensitive. Review before sharing.</footer></main></body></html>"""
