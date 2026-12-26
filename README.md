# Dental imaging · image geometry and detector rankings

Open `results/tables/` and `results/figures/` directly. CSVs preserve the reported precision, including negative results. Contrasts were computed before rounding.

| Files | Results |
| --- | --- |
| `transfer_ap50`, `cohort_sizes` | Tables 1 and A1. Observed vs. fixed source aspect (2.15235562), max side 1024. AP floor 0.001 for UFBA and 0.05 elsewhere. HITL has no calibration split. |
| `hitl_primary_contrasts`, `hitl_correct_numbered_matches`, `hitl_*recall`, `hitl_numbered_precision`, `hitl_ap*` | A2–A8. Paired differences, Holm-adjusted p values and six renderings of 588 cases. AP floor 0.05. |
| `ufba_ap_floor_*`, `ufba_ap50_contrasts`, `hitl_training_seeds` | A9–A11. Both floors, all eight contrasts with marginal and family intervals, and three matched seed pairs. Prefix seed suffixes with `20261129`. |
| `factorial_*`, `native_padding_*` | A12–A13. Correct numbered matches per case on source development and HITL. |
| `additional_metrics`, `inventory_top4`, `illustrative_counts` | Reported sensitivities, validation counts, exploratory controls from the project and Figure 1 counts without the radiograph. |
| `fresh_renderings.pdf`, `factorial.pdf`, `aspect_grid.pdf` | Figures 2, 3 and A1. Recall by rendering, resolution and detector policy, and the aspect sweep. |

Operating confidence is 0.25. A numbered match requires spatial overlap (IoU ≥ 0.5) and correct identity. `pp` means percentage points.

## Installation and CPU checks

Use Python 3.12 and Bash from the extracted root. These tests use synthetic boxes.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
python -m unittest discover -s tests -v
G=experiments.semantic_reports
python -m "$G.reproduce_geometry" --help
```

## Inputs for new runs

**The original split records, predictions, frozen scores and analysis JSON were absent from the source ZIP.** The commands below require additional inputs. The CSVs alone cannot reconstruct the original run. Use Linux with symlink support, compatible PyTorch wheels and CUDA for model runs.

The defaults are `data/`, `runs/` and `models/`. Override them with `DENTAL_DATA_ROOT`, `DENTAL_RUNS_ROOT` and `DENTAL_MODELS_ROOT` before setup. Use fresh directories and keep them fixed after preprocessing.

```bash
python -m pip install -r requirements.txt
python -m "$G.geometry_config"
```

Read the [credits and terms](DATA_SOURCES.md). The fetchers download images and training may retrieve pretrained weights.

* [DENTEX](https://zenodo.org/records/7812323) also needs the author's `validation_triple.json` in the data root. Earlier disease splits screen for image reuse.
* The fetchers use [AKUDENTAL](https://github.com/melihoz/AKUDENTAL) and [UFBA-425](https://doi.org/10.6084/m9.figshare.29827475.v1). Save the [OPG record](https://zenodo.org/api/records/10538750) as `metadata/opg250_source_metadata.json` under the runs root.
* Put [HITL v1](https://doctorsintheloop.com/teeth-segmentation-dataset/) at `hitl598/source/hitl_v1.zip` under the data root.

```bash
for part in dentex enumeration test validation akudental ufba425 opg250; do
  python -m "scripts.fetch_$part" || break
done
python -m scripts.prepare_v2
for part in enumeration akudental ufba425 opg250 hitl598; do
  python -m "$G.prepare_$part" || break
done
python -m "$G.extended_image_audit"
python -m "$G.source_overlap_sensitivity"
python -m "$G.audit_hitl_overlap"
```

Check each stage before continuing. Registration scripts report matches. Verify the two UFBA counterparts were excluded from OPG before inference. Matching `cohort_sizes.csv` alone cannot confirm the original case lists.

## Training and HITL evaluation

```bash
python -m "$G.train_yolo_enum" --model yolo11s.pt --seed 111
python -m "$G.train_yolo_enum" --model yolov8s.pt --seed 122
python -m "$G.train_rcnn_enum"
for seed in 2026112952 2026112954 2026112955; do
  python -m "$G.train_geometry_baseline" --condition control --seed "$seed"
  python -m "$G.train_geometry_baseline" --condition anisotropic --seed "$seed"
done
python -m "$G.geometry_pilot" --prepare
python -m "$G.geometry_hitl" --prepare
python -m "$G.geometry_hitl"
python -m "$G.geometry_hitl" --seed 2026112954
python -m "$G.geometry_hitl" --seed 2026112955
python -m "$G.geometry_hitl" --low-floor
python -m "$G.analyze_geometry_variants" --fresh
python -m "$G.geometry_factorial" --cohort dev
python -m "$G.geometry_factorial" --cohort hitl
python -m "$G.analyze_geometry_factorial"
python -m "$G.geometry_native_padding"
python -m "$G.analyze_geometry_padding"
```

## Four-cohort comparisons and exports

The original DENTEX and AKUDENTAL selection requires `runs/results/inventory/frozen_scores.jsonl.gz`. All four cohorts need both YOLO models' calibration and test JSONL files from `predict_enum` and a trusted presence scorer from `fit_enum_scores`. Use the original artifacts for an exact comparison.

```bash
python -m "$G.geometry_sweep" --cohort external
python -m "$G.geometry_sweep" --cohort external --dataset UFBA425 --floor 0.001 --minimal
python -m "$G.geometry_rcnn"
python -m "$G.geometry_rcnn" --longside1024
python -m "$G.geometry_rcnn" --only-ufba --low-floor
python -m "$G.geometry_rcnn" --only-ufba --low-floor --longside1024
python -m "$G.analyze_geometry_transfer"
python -m "$G.bootstrap_geometry_rank" --low-floor
```

With the complete run files, including training donor predictions from `predict_full_scores`, run the controls and exports below. Outputs go to `runs/results/geometry/`, separate from the bundled results. The optional figure flag `--include-example` embeds a local radiograph.

```bash
python -m "$G.check_geometry_batch"
python -m "$G.blind_controls"
python -m "$G.export_geometry_inventory_inputs"
python -m "$G.summarize_geometry_controls"
python -m "$G.reproduce_geometry" --with-ap
python -m "$G.make_geometry_tables"
python -m "$G.make_geometry_figures"
```
