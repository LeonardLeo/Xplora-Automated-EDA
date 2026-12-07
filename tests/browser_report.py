"""Browser smoke and responsive-layout checks on an actual generated report."""
from pathlib import Path
import json
import os
import pandas as pd
from playwright.sync_api import sync_playwright
from xplora_eda import analyse


def run():
    output = Path("results/browser")
    output.mkdir(parents=True, exist_ok=True)
    name = "long_column_" + "x"*180
    frame = pd.DataFrame({name: [1., 2., None, 100., 5., 6.],
                          "category": ["<script>private</script>", "other", None, "other", "a", "b"],
                          "target": [0, 1, 0, 1, 0, 1]})
    frame = pd.concat([frame]*10, ignore_index=True)
    path = output / "responsive-report.html"
    analyse(frame, target="target", task="classification", missing_investigation=True,
            missing_min_group_rows=3, mixed_columns=(name,'category','target'),
            subgroup_column='category',subgroup_fields=(name,'target'),subgroup_min_rows=3, shape_columns=(name,), uncertainty_columns=(name,), identifier_columns=(name,'category'), stratified_pairs=((name,'target'),), stratified_group='category', stratified_min_pairs=3).to_html(path)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for width, height in ((1440, 900), (390, 844)):
            page = browser.new_page(viewport={"width": width, "height": height})
            errors, external = [], []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("request", lambda request: external.append(request.url)
                    if request.url.startswith(("http://", "https://")) else None)
            page.goto(path.resolve().as_uri())
            assert page.get_by_role("heading", name="Xplora-Automated EDA", exact=True).count() == 1
            assert page.get_by_role("navigation", name="Report sections").count() == 1
            assert page.locator("script").count() == 0
            assert "private" not in page.locator("body").inner_text()
            page.get_by_role("link", name="Columns", exact=True).click()
            summary = page.locator("details > summary").first
            summary.focus()
            page.keyboard.press("Enter")
            assert summary.locator("..").get_attribute("open") is not None
            assert page.get_by_text("Type suggestion:", exact=False).count() >= 1
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), f"Horizontal page overflow at {width}px"
            page.get_by_role("link", name="Relationships", exact=True).click()
            heat = page.get_by_text("Pearson correlation heatmap", exact=True)
            heat.focus()
            page.keyboard.press("Enter")
            assert page.get_by_role("table", name="Pearson coefficients and paired-row counts").is_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "Heatmap overflow"
            assert not errors and not external, (errors, external)
            page.screenshot(path=str(output / f"report-{width}.png"), full_page=True)
            assert page.get_by_role("heading", name="Missingness investigation").is_visible()
            assert page.get_by_role("heading", name="Mixed-type relationships").is_visible()
            assert page.get_by_role("heading", name="Subgroup exploration").is_visible()
            assert page.get_by_role("heading", name="Distribution shape investigation").is_visible()
            assert page.get_by_role("heading", name="Missingness uncertainty").is_visible()
            assert page.get_by_role("heading", name="Identifier and target-copy screening").is_visible()
            assert page.get_by_role("heading", name="Stratified relationships").is_visible()
            assert page.get_by_role("link",name="Advanced diagnostics").is_visible()
            if width==390:
                assert page.locator(".scroll:not(.heat-scroll)").evaluate_all("(nodes) => nodes.some(n => n.scrollWidth > n.clientWidth)")
                assert page.locator(".bar-row > span").first.evaluate("(n) => n.getBoundingClientRect().width > 200")
                assert page.locator(".bar-row > span").first.get_attribute("title")==name
                assert len(page.locator(".bar-row > span").first.inner_text())<=55
                assert page.locator("#quality th").first.evaluate("(n) => getComputedStyle(n).whiteSpace === 'nowrap'")
            # Audit the real rendered document, including expanded sections.
            page.locator("details").evaluate_all("(nodes) => nodes.forEach(n => n.open = true)")
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "Expanded report overflow"
            page.screenshot(path=str(output / f"expanded-report-{width}.png"),full_page=True)
            page.add_script_tag(path=os.environ["XPLORA_AXE_JS"])
            audit = page.evaluate("async () => await axe.run(document, {runOnly: {type: 'tag', values: ['wcag2a','wcag2aa','wcag21a','wcag21aa']}})")
            violations = [{"id": v["id"], "impact": v["impact"], "nodes": len(v["nodes"])} for v in audit["violations"]]
            (output / f"accessibility-{width}.json").write_text(json.dumps(violations, indent=2), encoding="utf-8")
            print(f"Accessibility {width}px: {json.dumps(violations)}")
            assert not violations, violations
            page.close()
        browser.close()
    print("Chromium smoke tests passed at desktop and mobile widths")


if __name__ == "__main__":
    run()
