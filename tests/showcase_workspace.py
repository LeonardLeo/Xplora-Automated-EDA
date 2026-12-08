"""Capture representative real-data views as well as separate stress tests."""
from pathlib import Path
import base64
from sklearn.datasets import load_wine
from playwright.sync_api import sync_playwright
from xplora_eda import analyse
out=Path("results/showcase");out.mkdir(parents=True,exist_ok=True)
wine=load_wine(as_frame=True).frame.rename(columns={"target":"cultivar"})
wine["cultivar"]=wine["cultivar"].map({0:"Cultivar 1",1:"Cultivar 2",2:"Cultivar 3"})
report=analyse(wine,target="cultivar",task="classification",subgroup_column="cultivar",subgroup_fields=("alcohol","color_intensity"),pca_components=3,include_values=True)
path=out/"wine.html";report.to_interactive_html(path)
def capture(page,name):
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+2")
    data=page.screenshot(path=str(out/(name+".jpg")),type="jpeg",quality=86)
    encoded=base64.b64encode(data).decode()
    for i in range(0,len(encoded),6000):print(f"CAPTURE {name} {i} {encoded[i:i+6000]}")
with sync_playwright() as pw:
    b=pw.chromium.launch()
    page=b.new_page(viewport={"width":1440,"height":900})
    errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
    page.route("http**/*",lambda route:route.abort())
    page.goto(path.resolve().as_uri())
    assert "178" in page.locator(".metrics").inner_text()
    capture(page,"overview")
    def nav(label):page.locator(".sidebar").get_by_role("button",name=label,exact=True).click()
    nav("Column profiles");page.get_by_role("searchbox",name="Search",exact=True).fill("alcohol");page.locator(".catalogue > button").first.click()
    page.get_by_role("button",name="Distribution",exact=True).click();assert page.locator(".histogram-svg rect.histogram-bin").count() == 12;page.locator(".detailview").scroll_into_view_if_needed();capture(page,"distribution")
    nav("Numeric relationships");capture(page,"relationships")
    nav("Subgroup exploration");assert page.locator(".quartile-svg circle").count()==3;capture(page,"subgroups")
    nav("Target overview");capture(page,"target")
    nav("Principal components");capture(page,"pca")
    nav("Column profiles");page.get_by_role("button",name="Compare distributions",exact=True).click();capture(page,"distribution-explorer")
    page.goto((Path("results/interactive")/"advanced.html").resolve().as_uri())
    nav("Time-series diagnostics");page.get_by_label("Temporal measurement",exact=True).select_option(label="reading");page.get_by_label("Seasonal period",exact=True).select_option(label="Period 7 steps");page.get_by_role("img",name="Detrended phase medians for period 7").scroll_into_view_if_needed();capture(page,"temporal")
    nav("Data quality");capture(page,"missingness")
    page.close()
    page=b.new_page(viewport={"width":390,"height":844});page.goto(path.resolve().as_uri());capture(page,"mobile")
    assert not errors,errors
    b.close()
