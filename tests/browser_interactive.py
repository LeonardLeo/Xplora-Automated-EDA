"""Actual Chromium snapshots of dummy data, with interaction assertions."""
from pathlib import Path
import json
import time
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
            page.screenshot(path=str(out/f"overview-{width}.png"))
            def nav(name):
                if width<=760:
                    page.locator(".mobile-nav select").select_option(label=name)
                else:
                    page.locator(".sidebar").get_by_role("button",name=name,exact=True).click()
            nav("Column profiles")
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
            page.get_by_role("searchbox").fill("measurement_199")
            assert page.locator(".catalogue > button").count()==1
            page.locator(".catalogue > button").first.click()
            assert page.locator(".detailview").first.is_visible()
            page.screenshot(path=str(out/f"profile-{width}.png"))
            page.get_by_role("button",name="Distribution",exact=True).click()
            page.screenshot(path=str(out/f"distribution-{width}.png"))
            page.get_by_role("button",name="← Back to results",exact=True).click()
            assert page.locator(".catalogue > button").count()==1
            nav("Numeric relationships")
            assert page.locator(".heat-grid tbody tr").count()==(7 if width>=1200 else 4 if width>=761 else 2)
            page.screenshot(path=str(out/f"relationships-{width}.png"))
            page.get_by_role("button",name="Pair results",exact=True).click()
            assert page.locator(".result-card" if width<=760 else "tbody tr").count()==(5 if width<=760 else 10)
            assert "19,900" in page.locator(".pager .range").inner_text()
            page.screenshot(path=str(out/f"pairs-{width}.png"))
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            assert not errors and not external,(errors,external)
            results.append({"width":width,"load_seconds":elapsed,"live_nodes":page.locator("#workspace *").count()})
            page.close()
        page=browser.new_page(viewport={"width":1440,"height":900})
        page.goto(wide.resolve().as_uri());page.locator(".sidebar").get_by_role("button",name="Column profiles",exact=True).click()
        assert page.locator(".catalogue > button").count()==10
        page.get_by_role("searchbox").fill("field_0999");assert page.locator(".catalogue > button").count()==1
        page.screenshot(path=str(out/"thousand-search.png"));page.close()
        page=browser.new_page(java_script_enabled=False);page.goto(small.resolve().as_uri());assert page.get_by_role("heading",name="Column profiles").is_visible();page.close()
        browser.close()
    (out/"metrics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print("Interactive browser checks passed",json.dumps(results))

if __name__=="__main__":
    main()
