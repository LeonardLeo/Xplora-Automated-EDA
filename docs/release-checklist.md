# Release checklist

- Verify all current commit workflows, including minimum dependencies and platform checks.
- Compare numerical outputs with reference implementations.
- Inspect browser screenshots and perform manual keyboard and assistive-technology review.
- Review runtime licence inventory and bundled notices; verify the approved Apache-2.0 licence.
- Verify package names and ownership; build and install both distributions in a clean environment.
- Publish only following approval. No automatic publishing from development branches.
- EDA owns descriptive exploration and report generation; Xplora owns data contracts and preparation; BuildML owns model workflows. Avoid competing implementations of model training.


## Release audit: 8 December 2026

The [recorded dependency review](https://github.com/LeonardLeo/Xplora-Automated-EDA/actions/runs/48091409880) reported no broken requirements and no known vulnerabilities in its scanned environment. This is a point-in-time result, not a guarantee of security.

| Installed distribution | Version in reviewed run | Licence metadata reported |
| --- | --- | --- |
| pandas | 2.3.3 | BSD classifier |
| NumPy | 2.4.6 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| SciPy | 1.17.1 | BSD classifier |
| python-dateutil | 4.0.0 | BSD-3-Clause |
| pytz | 2026.6 | MIT classifier |
| tzdata | 2026.6 | No expression or classifier in log; inspect full metadata and notice |

The enhanced inventory saves installed notice files, their SHA-256 hashes and metadata for review. It does not grant legal clearance. Review the actual notices from the new run, including bundled components of numerical libraries. The wheel check now includes interactive HTML generation outside the source checkout.

### Remaining publication gates

- Apache-2.0 selected by the maintainer on 8 December 2026. The licence text and package metadata are prepared; verify both built distributions and third-party notices before publication.
- Confirm ownership and availability of the intended PyPI distribution name directly through the maintainer account. Search results alone do not establish name availability.
- Inspect the enhanced notice inventory and verify installed-wheel report exports and current integration workflows.
- Verify the final screenshot suite and all public examples against the final accepted revision.
- Record the actual release decision separately from development branch acceptance. No PyPI upload or public release is authorised here.
