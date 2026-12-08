"""Actual Chromium snapshots of dummy data, with interaction assertions."""
from pathlib import Path
import json
import time
import os
import csv
from xplora_eda.interactive import render_workspace
import pandas as pd
import numpy as np
from playwright.sync_api import sync_playwright
from xplora_eda import analyse

def main():
    out=Path("results/interactive");out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42)
    frame=pd.DataFrame(rng.normal(size=(100,200)),columns=[f"measurement_{i:03}" for i in range(200)])
    frame.loc[:39,"measurement_000"]=np.nan
    frame["site"]=["north"]*50+["south"]*50
    frame["<script>alert(1)</script>"]=np.arange(100)
    report=analyse(frame,max_correlation_columns=200,methods=("pearson",),missing_investigation=True,
                   subgroup_column="site",subgroup_fields=("measurement_000",),pca_components=3)
    path=out/"wide.html";report.to_interactive_html(path)
    small=out/"small.html";analyse(frame.iloc[:,:5]).to_interactive_html(small)
    wide=out/"thousand.html";analyse(pd.DataFrame(np.arange(5000).reshape(5,1000),columns=[f"field_{i:04}" for i in range(1000)]),max_correlation_columns=2).to_interactive_html(wide)
    # Presentation-only fixture: current analytical group cap remains unchanged.
    groups=[{"group":f"Group {i:03}","rows":50,"fields":[{"column":"reading","missing_fraction":i/1000,"finite_rows":50,"median":float(i)}]} for i in range(500)]
    group_summary={"subgroups":{"groups":groups,"covered_rows":25000,"sample_rows":25000,"interpretation":"Generated presentation stress fixture."},"exact_integer":2**63+1}
    groups_path=out/"groups-500.html"
    groups_path.write_text(render_workspace('<html><head><style></style></head><body><main><section><h2>Subgroup exploration</h2><p>Generated fixture</p></section></main></body></html>',title="Xplora group fixture",subtitle="Presentation only",metrics=[],summary=group_summary),encoding="utf-8")
    dates=pd.date_range("2025-01-01",periods=96,freq="D")
    step=np.arange(96)
    temporal_frame=pd.DataFrame({"date":dates,"reading":step+3*np.sin(2*np.pi*step/7),
                                 "secondary":step*.5,"target":step*2})
    temporal_frame.loc[4,"reading"]=np.nan
    advanced=analyse(temporal_frame,target="target",task="regression",time_column="date",
                     frequency="1D",seasonal_lags=(7,),trend=True,pca_components=2,
                     missing_investigation=True)
    advanced_path=out/"advanced.html";advanced.to_interactive_html(advanced_path)
    results=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True)
        for width,height in [(1440,900),(768,1024),(390,844),(320,740)]:
            page=browser.new_page(viewport={"width":width,"height":height})
            errors=[];external=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.on("request",lambda r:external.append(r.url) if r.url.startswith(("https:","http:")) else None)
            start=time.perf_counter();page.goto(path.resolve().as_uri())
            page.get_by_role("heading",name="Overview",exact=True).wait_for()
            elapsed=time.perf_counter()-start
            assert page.get_by_role("heading",name="Missingness hotspots").is_visible()
            assert page.get_by_role("heading",name="Field composition").is_visible()
            page.screenshot(path=str(out/f"overview-{width}.png"))
            def nav(name):
                if width<=760:
                    page.locator(".mobile-nav select").select_option(label=name)
                else:
                    page.locator(".sidebar").get_by_role("button",name=name,exact=True).click()
            nav("Column profiles")
            page.get_by_role("button",name="Compare distributions",exact=True).click()
            assert page.locator(".catalogue").count()==0
            page.get_by_role("searchbox",name="Find field").fill("measurement_199")
            page.get_by_label("Field",exact=True).select_option(label="measurement_199")
            assert page.get_by_role("img",name="Distribution of measurement_199").is_visible()
            page.get_by_label("Measure",exact=True).select_option("share")
            page.screenshot(path=str(out/f"distribution-explorer-{width}.png"))
            page.get_by_role("button",name="Field profiles",exact=True).click()
            assert page.locator('[data-kind="distribution-explorer"]').count()==0
            assert page.locator(".catalogue > button").count()==(5 if width<=760 else 10)
            page.screenshot(path=str(out/f"catalogue-{width}.png"))
            page.get_by_label("Data type").select_option("categorical")
            assert page.locator(".catalogue > button").count()==1
            page.get_by_label("Data type").select_option("")
            page.get_by_label("Sort by").select_option("missing")
            assert "measurement_000" in page.locator(".catalogue > button").first.inner_text()
            page.get_by_label("Sort by").select_option("original")
            page.get_by_role("button",name="Next",exact=True).click()
            assert ("6–10" if width<=760 else "11–20") in page.locator(".pager .range").inner_text()
            page.get_by_role("searchbox",name="Search",exact=True).fill("measurement_199")
            assert page.locator(".catalogue > button").count()==1
            page.locator(".catalogue > button").first.click()
            assert page.locator(".detailview").first.is_visible()
            page.screenshot(path=str(out/f"profile-{width}.png"))
            page.get_by_role("button",name="Distribution",exact=True).click()
            page.screenshot(path=str(out/f"distribution-{width}.png"))
            page.get_by_role("button",name="← Back to results",exact=True).click()
            assert page.locator(".catalogue > button").count()==1
            nav("Overview")
            nav("Column profiles")
            assert page.get_by_role("searchbox",name="Search",exact=True).input_value()=="measurement_199"
            assert page.locator(".catalogue > button").count()==1
            nav("Numeric relationships")
            assert page.locator(".heat-grid tbody tr").count()==(7 if width>=1200 else 4 if width>=761 else 2)
            page.screenshot(path=str(out/f"relationships-{width}.png"))
            page.get_by_label("Variable order").select_option("cluster")
            assert page.get_by_text("Average-linkage order",exact=False).is_visible()
            page.screenshot(path=str(out/f"clustered-{width}.png"))
            page.get_by_label("Minimum pairs",exact=True).fill("1000")
            page.get_by_label("Minimum pairs",exact=True).press("Tab")
            assert page.get_by_text("Clustering unavailable",exact=False).is_visible()
            page.get_by_label("Minimum pairs",exact=True).fill("0")
            page.get_by_label("Minimum pairs",exact=True).press("Tab")
            page.get_by_label("Variable order").select_option("original")
            page.get_by_role("button",name="Pair results",exact=True).click()
            if width>=1200:
                assert page.locator(".toolbar .control").first.evaluate("(n) => n.parentElement.classList.contains('toolbar')")
                assert page.locator(".toolbar").first.evaluate("(n) => n.getBoundingClientRect().height < 160")
            assert page.locator(".result-card" if width<=760 else "tbody tr").count()==(5 if width<=760 else 10)
            assert "19,900" in page.locator(".pager .range").inner_text()
            page.screenshot(path=str(out/f"pairs-{width}.png"))
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            if width<=760:page.get_by_text("Filters & display",exact=True).click()
            page.get_by_role("searchbox").fill("measurement_199")
            with page.expect_download() as event:page.get_by_role("button",name="Export filtered CSV",exact=True).click()
            csv_path=event.value.path()
            with open(csv_path,encoding="utf-8",newline="") as stream:exported=list(csv.reader(stream))
            assert len(exported)>10 and all("measurement_199" in r[:2] for r in exported[1:])
            nav("Overview")
            nav("Numeric relationships")
            assert page.get_by_role("searchbox").input_value()=="measurement_199"
            assert page.get_by_role("button",name="Pair results",exact=True).get_attribute("aria-pressed")=="true"
            page.get_by_role("searchbox").fill("")
            if os.environ.get("XPLORA_AXE_JS"):
                page.evaluate(Path(os.environ["XPLORA_AXE_JS"]).read_text(encoding="utf-8"))
                audit=page.evaluate("async () => await axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa']}})")
                violations=[{"id":v["id"],"impact":v["impact"]} for v in audit["violations"]]
                (out/f"accessibility-{width}.json").write_text(json.dumps(violations,indent=2),encoding="utf-8")
                print(f"Interactive accessibility {width}: {violations}")
                assert not violations,violations
            assert not errors and not external,(errors,external)
            results.append({"width":width,"load_seconds":elapsed,"live_nodes":page.locator("#workspace *").count()})
            page.close()
        for width,height in [(1440,900),(768,1024),(390,844),(320,740)]:
            page=browser.new_page(viewport={"width":width,"height":height})
            errors=[];external=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.on("request",lambda r:external.append(r.url) if r.url.startswith(("https:","http:")) else None)
            page.goto(advanced_path.resolve().as_uri())
            def nav_advanced(name):
                if width<=760:page.locator(".mobile-nav select").select_option(label=name)
                else:page.locator(".sidebar").get_by_role("button",name=name,exact=True).click()
            nav_advanced("Target overview")
            page.get_by_label("Association measure",exact=True).select_option("spearman")
            page.get_by_label("Find target feature",exact=True).fill("secondary")
            target=page.locator('[data-kind="target-explorer"]')
            assert target.get_by_role("rowheader",name="secondary",exact=True).is_visible()
            page.get_by_label("Minimum paired observations",exact=True).fill("1000")
            assert target.get_by_text("No matching associations.",exact=True).is_visible()
            page.get_by_label("Minimum paired observations",exact=True).fill("0")
            page.get_by_label("Find target feature",exact=True).fill("")
            page.screenshot(path=str(out/f"target-{width}.png"))
            nav_advanced("Time-series diagnostics")
            page.get_by_label("Temporal measurement",exact=True).select_option(label="reading")
            assert page.get_by_text("Theil-Sen slope per step:",exact=False).is_visible()
            page.get_by_label("Seasonal period",exact=True).select_option(label="Period 7 steps")
            assert page.get_by_role("img",name="Detrended phase medians for period 7").is_visible()
            page.screenshot(path=str(out/f"temporal-{width}.png"))
            nav_advanced("Principal components")
            assert page.get_by_role("img",name="Explained variance bars and cumulative variance line").is_visible()
            page.get_by_label("Inspect component",exact=True).select_option(label="PC 2")
            page.screenshot(path=str(out/f"pca-{width}.png"))
            nav_advanced("Data quality")
            assert page.get_by_role("heading",name="Missingness pattern matrix",exact=True).is_visible()
            page.screenshot(path=str(out/f"missingness-{width}.png"))
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            assert not errors and not external,(errors,external)
            page.close()
        page=browser.new_page(viewport={"width":1440,"height":900})
        page.goto(wide.resolve().as_uri());page.locator(".sidebar").get_by_role("button",name="Column profiles",exact=True).click()
        assert page.locator(".catalogue > button").count()==10
        page.get_by_role("searchbox",name="Search",exact=True).fill("field_0999");assert page.locator(".catalogue > button").count()==1
        page.screenshot(path=str(out/"thousand-search.png"));page.close()
        page=browser.new_page(viewport={"width":1440,"height":900})
        page.goto(groups_path.resolve().as_uri());page.locator(".sidebar").get_by_role("button",name="Subgroup exploration",exact=True).click()
        page.get_by_text("Select groups (up to 5)",exact=True).click()
        page.get_by_role("button",name="Clear groups",exact=True).click()
        page.get_by_label("Search groups").fill("Group 499")
        page.get_by_label("Group 499 · 50 rows").check()
        assert "Group 499" in page.locator(".table-frame").inner_text()
        assert page.locator(".group-chart").get_by_text("49.9%",exact=True).is_visible()
        page.screenshot(path=str(out/"groups-500.png"))
        with page.expect_download() as event:page.get_by_role("button",name="Export JSON",exact=True).click()
        assert json.loads(Path(event.value.path()).read_text(encoding="utf-8"))["exact_integer"]==2**63+1
        page.close()
        page=browser.new_page(java_script_enabled=False);page.goto(small.resolve().as_uri());assert page.get_by_role("heading",name="Column profiles").is_visible();page.close()
        browser.close()
    (out/"metrics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print("Interactive browser checks passed",json.dumps(results))

if __name__=="__main__":
    main()
