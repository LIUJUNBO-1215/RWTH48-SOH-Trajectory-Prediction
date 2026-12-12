# Two-scale diagnostic resource allocation for lithium-ion battery SOH trajectory prediction

**Author:** Junbo Liu  
**Affiliation:** School of Electrical Engineering, Chongqing University, Chongqing, China  
**Original data:** [RWTH Aachen University battery dataset](https://doi.org/10.18154/RWTH-2021-04545)

## Overview

This repository contains research code, selected derived data, experimental results and figures for long-horizon lithium-ion battery state-of-health (SOH) trajectory prediction. The study evaluates 47 eligible cells using leave-one-battery-out validation and investigates RefAhFraction and FixedTime measurement representations, equal-budget observation scheduling, joint diagnostic-resource allocation and adaptive PRT measurements.

## Directory layout

| Directory | Contents and purpose |
|---|---|
| `src/` | 18 primary research Python programs (01–18), plus seven recovered helper modules (19–25): SOH preprocessing, partial-cycle HI extraction, ranking/ablation, XGBoost and SafeResidualMoE models, observation scheduling, resource optimization, adaptive PRT, and statistical postprocessing.  |
| `configs/` | Recovered frozen experimental configurations for preprocessing and timing/resource studies. |
| `data/tables/` | Eight machine-readable tables named `Table_S1.csv`–`Table_S8.csv`. Archive filenames are retained for stable references. |
| `data/rankings/` | Complete 141 (47 cells × 3 horizons) source-only HI ranking groups with 73 indicators/group; selected-HI manifest and rank-frequency aggregation. |
| `data/features/` | Candidate-HI and dual-platform feature registries describing available diagnostic inputs. |
| `data/ORIGINAL_DATA_SOURCE.md` | Location, DOI, and access information for RWTH raw data, which are not duplicated here. |
| `results/preprocessing/` | Node coverage, battery-level reachability, and model eligibility records. |
| `results/ablation/` | Detailed Top-K out-of-fold evaluation metrics covering 60 configurations. |
| `results/scheduling/` | Outer-fold schedule evaluations and pooled timing/accuracy metrics. |
| `results/resources/` | Outer-fold joint resource-search results and target-specific operating-point metrics. |
| `results/adaptive/` | PRT decision traces, per-cell stopping outcomes, and pooled threshold comparisons. |
| `results/predictions/` | Battery-level fixed/adaptive and XGBoost/SafeResidualMoE comparisons. |
| `results/statistics/` | Horizon-stratified and battery-paired bootstrap outputs. |
| `figures/main/` | **The eight final main-text figures** in PNG: `Figure_01.png` through `Figure_08.png`. |
| `figures/appendix/` | Two supplementary figures in PNG: `Figure_A1.png`, `Figure_A2.png`. |
| `tests/` | `check_archive_integrity.py`: checks file structure, 141×73 rankings, key expected row counts, Python syntax and compilation, numbered script references, known local-path patterns, figure presence, and exact-byte duplicate detection. |
| `docs/` | Archive contents, validation checks and input requirements. |

## Manuscript tables and archived data

Supplementary Tables S1–S5 correspond to archived data files `Table_S3.csv`–`Table_S6.csv` and `Table_S8.csv`, respectively. The archive filenames remain unchanged. Supplementary Figures S1 and S2 correspond to `figures/appendix/Figure_A1.png` and `figures/appendix/Figure_A2.png`, respectively.

| Paper item | CSV in this repository | Content |
|---|---|---|
| HI dictionary (manuscript archive citation) | `data/tables/Table_S1.csv` | 73 enabled HI definitions and units |
| Top-K results (manuscript archive citation) | `data/tables/Table_S2.csv` | 60 predictor × horizon × K configurations |
| Supplementary Table S1 | `data/tables/Table_S3.csv` | RefAhFraction uniform vs. optimized L2–L6 results |
| Supplementary Table S2 | `data/tables/Table_S4.csv` | Two-platform L2–L6 timing/accuracy comparison |
| Supplementary Table S3 | `data/tables/Table_S5.csv` | Objective-specific joint resource policies |
| Supplementary Table S4 | `data/tables/Table_S6.csv` | 25 Holm-adjusted comparisons |
| Held-out battery results (manuscript archive citation) | `data/tables/Table_S7.csv` | 47 battery-level summary records |
| Supplementary Table S5 | `data/tables/Table_S8.csv` | Three PRT stopping settings |
| Fold-wise HI rankings | `data/rankings/01_source_only_hi_ranking.csv` | 10,293 records = 141 groups × 73 HIs |

## Figures and related research outputs

The final figure images are provided under `figures/`. The table identifies related archived evidence and analysis stages; original plotting input availability is described in [the reproduction notes](docs/reproduction_status.md).

| Figure | Topic | Retained related evidence | Code stage |
|---|---|---|---|
| Fig. 1 | Cycling-SOH trajectories and interquartile range | RWTH raw data (external); preprocessing coverage in `results/preprocessing/` | `src/01_preprocess_soh_labels.py` |
| Fig. 2 | Early diagnostic HI contrasts at comparable SOH | HI definitions and registries in `data/`; external RWTH data | `src/02_build_refah_features.py` |
| Fig. 3 | Two-scale methods framework | Methods summarized in `src/` and `README.md` | Multiple stages |
| Fig. 4 | Within-cycle measurement duration and fraction | `results/preprocessing/` and external RWTH data | `src/02_build_refah_features.py` |
| Fig. 5 | RefAhFraction schedule optimization and predictions | `results/scheduling/`, `results/predictions/` | `src/10_schedule_and_resource_search.py` |
| Fig. 6 | FixedTime timing and resource comparison | `data/tables/Table_S4.csv`; `results/scheduling/` | `src/08_fixedtime_common_pipeline.py`, `src/10_schedule_and_resource_search.py` |
| Fig. 7 | Adaptive PRT decisions and resource/error differences | `results/adaptive/`, `data/tables/Table_S8.csv` | `src/12_adaptive_prt_policy.py`, `src/16_finalize_adaptive_results.py` |
| Fig. 8 | Horizon-specific changes and predictor robustness | `results/statistics/`, `results/predictions/` | `src/14_paired_statistical_tests.py`, `src/18_compare_fixed_and_adaptive.py` |
| Figure S1 | Top-K ablation | `data/tables/Table_S2.csv`, `results/ablation/` | `src/05_rank_hi_topk_ablation.py` |
| Figure S2 | Holm-adjusted horizon-by-L evidence | `data/tables/Table_S6.csv`, `results/statistics/` | `src/14_paired_statistical_tests.py`, `src/15_generate_statistical_figures.py` |

## Installation and usage

The recorded research environment is Windows (Miniconda), with Python 3.9.25, XGBoost 2.0.3, scikit-learn 1.3.2 and TensorFlow 2.10.1. Selected package versions are listed in `requirements.txt`. The recorded GPU environment includes CUDA Toolkit 11.2.2 and cuDNN 8.1.0.77.

To set up a separate environment, use:

```bash
conda create -n rwth48 python=3.9.25
conda activate rwth48
python -m pip install -r requirements.txt
python -m pip check
python tests/check_archive_integrity.py
```

For native Windows TensorFlow GPU execution, the corresponding Conda GPU packages are:

```bash
conda install -c conda-forge cudatoolkit=11.2.2 cudnn=8.1.0.77
```

See [reproduction notes](docs/reproduction_status.md) for the recorded environment and validation scope.

Download the original RWTH data from the DOI above and extract `Rohdaten/` into `workspace/Rohdaten/`. By default, the preprocessing script writes to `workspace/RWTH48_全流程输出_V4/`.

```bash
python src/01_preprocess_soh_labels.py --help
python src/01_preprocess_soh_labels.py
```

The preprocessing command requires the original data. Subsequent analysis stages use their corresponding intermediate inputs and script-specific settings. The archive integrity test checks the retained files without training models.

## Source program index

| File | Purpose |
|---|---|
| `src/01_preprocess_soh_labels.py` | Raw waveform audit, cleaning and SOH label preprocessing |
| `src/02_build_refah_features.py` | RefAhFraction feature extraction |
| `src/03_build_fixedtime_features.py` | FixedTime and Event feature extraction |
| `src/04_clean_shared_disturbances.py` | Shared disturbance cleaning |
| `src/05_rank_hi_topk_ablation.py` | Source-only HI ranking and Top-K ablation |
| `src/06_train_trajectory_xgboost.py` | Horizon-aware XGBoost trajectory modeling |
| `src/07_fixedtime_hi_ranking.py` | FixedTime ranking and Top-K evaluation |
| `src/08_fixedtime_common_pipeline.py` | Common FixedTime adapters and feature engineering; synthetic self-test |
| `src/09_platform_sensor_ablation.py` | Platform-aware sensor modality and RUL ablation |
| `src/10_schedule_and_resource_search.py` | Timing schedules and joint diagnostic-resource search |
| `src/11_early_boundary_review.py` | Early-boundary and SOH closeout checks |
| `src/12_adaptive_prt_policy.py` | Adaptive PRT scheduling |
| `src/13_safe_residual_moe.py` | Safeguarded residual mixture-of-experts |
| `src/14_paired_statistical_tests.py` | Paired and horizon-stratified statistical evidence |
| `src/15_generate_statistical_figures.py` | Statistical figure generation and closure |
| `src/16_finalize_adaptive_results.py` | Adaptive primary results finalization |
| `src/17_transfer_policy_to_moe.py` | Adaptive policy transfer to SafeResidualMoE |
| `src/18_compare_fixed_and_adaptive.py` | Final fixed/adaptive paired comparison |
| `src/19_fixedtime_ranking_helper.py` | Historical FixedTime HI-ranking and model helper |
| `src/20_trajectory_lobo_helper.py` | Historical LOBO trajectory-modeling helper |
| `src/21_rul_topk_helper.py` | Historical RUL-specific HI Top-K helper |
| `src/22_full_life_soh_helper.py` | Historical full-life SOH modeling helper |
| `src/23_event_tree_helper.py` | Historical Event tree-model helper |
| `src/24_event_sparse_search_helper.py` | Historical Event sparse-diagnosis helper |
| `src/25_fixedtime_sparse_search_helper.py` | Historical FixedTime sparse-diagnosis helper |

## Citation and reuse

Please cite the archived software and the original RWTH battery dataset when using the research materials. Citation metadata are provided in `CITATION.cff`. The original dataset is subject to its provider's terms. No separate software license has been specified for this repository.
