# Reproduction notes

## Archived materials and validation

- Eight machine-readable summary tables (73, 60, 5, 10, 8, 25, 47 and 3 rows).
- Source-only HI rankings: 141 groups of 73 indicators (10,293 records), with consistent Top2 feature codes.
- Twenty-five Python source files (18 main programs and seven helper modules); syntax and compilation checks passed.
- Eight main-text figures and two supplementary figures.
- Archived table snapshots were previously compared against retained result exports.
- Twenty-four command-line entry points displayed help; module 08 passed its synthetic feature-engineering self-test; dynamic preprocessing imports in modules 02 and 03 were checked.

Run `python tests/check_archive_integrity.py` from the repository root to check the retained archive.

## Inputs and environment

The original raw RWTH data are obtained separately from https://doi.org/10.18154/RWTH-2021-04545. The historical research scripts require stage-specific intermediate inputs, including V4 preprocessing caches, V4.5A/V4.5B/V4.6A tables, strict-segment and operational-EOL bundles, and fold caches. The archive does not include all of these inputs or their generating scripts, all per-battery reference-capacity provenance fields, full pointwise true/predicted SOH arrays and validity masks, or all original figure-generation inputs.

Default local paths have been redirected to the repository-relative workspace, internal script references updated, and seven helper modules included. The configuration files retain scientific settings and may require script-specific configuration. The Windows Miniconda research environment was inspected on 12 December 2026. Python, GPU libraries and selected installed package versions are documented in `README.md` and `requirements.txt`. The existing environment passed `python -m pip check` as reported by the author. The Conda revision history does not record all pip package changes; the package list is a recorded environment snapshot rather than a verified historical lockfile. A fresh installation from the selected requirements has not been tested.

## Validation scope

The retained results and file consistency have been checked. An end-to-end rerun from raw waveforms, model retraining and exact regeneration of all figures have not been verified for this archive.
