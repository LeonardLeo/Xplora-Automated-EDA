# Interactive reporting workspace

Use report.to_interactive_html("workspace.html") for a self-contained offline workspace. The static to_html() export remains available and is still the default. No analysis is rerun or changed by navigation, filtering, pagination or presentation controls.

- Persistent desktop navigation and a compact mobile section selector.
- Lazy rendering of the active panel and selected details; 10 default items per desktop page, 5 on mobile, optional 25/50/100.
- Search across table rows, column visibility, sortable desktop tables, mobile result cards and optional table view.
- Separate matrix and pair-results tabs; responsive initial matrix size, up to 12 computed variables selected, method/support/strength controls.
- Searchable field catalogue, type and sort controls, individual profile tabs.
- Up to five reported subgroups compared at once, with measurement selection and paginated group search. Analytical group limits remain separate.
- Structured navigation of nested JSON diagnostics.
- Filtered CSV exports use visible columns and all matching rows, not only the active page. Values beginning with spreadsheet formula characters are escaped when appropriate. Complete JSON is exported directly from the original serialised analytical results (including large integers), not from a JavaScript numeric round-trip.
- A static fallback is included for browsers with scripts disabled. It can be large because the static content and interactive payload are both embedded. For archival printing, use to_html().
- Reports are local and contain aggregate information; review before sharing. The engine consumes only internally generated escaped HTML. No external assets or network requests are needed.

The browser stress workflow creates synthetic datasets with 5, 202 and 1000 columns, computes 19,900 numeric pairs, and tests a 500-group presentation-only fixture. The latter does not increase the analysis engine's existing group cap. Screenshots are taken at 1440, 768, 390 and 320 CSS pixels. Accessibility scans are automated checks, not a full manual accessibility certification.

Navigation retains table searches, sorting, column visibility, page sizes, current pages, profile selections, diagnostic tabs, matrix variables and group selections in report-local memory. No browser storage is used; reopening or refreshing a report starts a fresh session.

The overview includes missingness hotspots and field composition derived from the report. These summaries describe observed data, not acceptance decisions.

Correlation widgets reference the original complete-report payload instead of duplicating its pair records. The full static fallback remains embedded, so large exports still require memory proportional to the computed report.

The matrix supports optional deterministic average-linkage ordering using 1 − |r| for the selected variables (at most 12). If any selected pair lacks a finite coefficient or minimum support, original order is retained with an explanation. This changes only presentation, not calculated coefficients; it is not a test of latent clusters. Subgroup selection also displays a directly labelled missingness bar comparison for the chosen measurement.
