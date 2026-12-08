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

### Pre-publication audit snapshot

See the [0.1.0 release record](publishing.md#release-record) for the completed publication and verification.

- Apache-2.0 selected by the maintainer on 8 December 2026. The licence text and package metadata are prepared; verify both built distributions and third-party notices before publication.
- Confirm ownership and availability of the intended PyPI distribution name directly through the maintainer account. Search results alone do not establish name availability.
- Inspect the enhanced notice inventory and verify installed-wheel report exports and current integration workflows.
- Verify the final screenshot suite and all public examples against the final accepted revision.
- Record the actual release decision separately from development branch acceptance. No PyPI upload or public release is authorised here.

## Notice archive review

Reviewed the main-branch audit artifact from run 48099878571. The six third-party distributions contain 31 notice-file references. All referenced SHA-256 hashes matched the archived bytes. tzdata declares Apache-2.0 in its full metadata and includes an Apache notice. NumPy's wheel notice describes OpenBLAS and GCC runtime components (GPL with the GCC Runtime Library Exception and LGPL for libquadmath); top-level permissive metadata does not fully describe bundled components. The dateutil notice includes Apache-licensed portions alongside its BSD-3-Clause metadata. The project distributes its own pure-Python code and assets, not vendored runtime wheels or these binary libraries. Preserve dependency notices if redistributing any third-party components. This is a technical review of the sampled archives, not a legal opinion or a guarantee about future versions or other platform wheels.
