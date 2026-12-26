"""Format the 17 experimental tables from geometry analysis JSON files as CSV."""

import csv
import json

from .geometry_config import L


RESULT = L / "results" / "geometry"
OUTPUT = RESULT / "tables"
MODELS = [
    ("enum_yolo11s_seed111", "YOLO11s"),
    ("enum_yolov8s_seed122", "YOLOv8s"),
    ("rcnn_stock", "Faster R-CNN stock"),
    ("rcnn_long1024", "Faster R-CNN long1024"),
]
VARIANTS = [
    "native", "letterbox512", "stretch512", "restored512",
    "source_median512", "degradation_control",
]


def load(name):
    return json.loads((RESULT / name).read_text(encoding="utf-8"))


def f(x, d=2):
    return f"{x:.{d}f}"


def interval(record, scale=1):
    return [f(x * scale) for x in (record["mean"], *record["ci95"])]


def table(name, columns, rows):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(rows)


def main():
    fresh = load("fresh_analysis.json")
    transfer = load("transfer_analysis.json")
    factor = load("factorial_analysis.json")
    controls = load("control_sensitivities.json")
    rank = load("rank_bootstrap_lowfloor.json")
    blind = load("blind_control_summary.json")["summary"]
    padding = load("native_padding_analysis.json")
    primary = fresh["paired_comparisons"]["primary_family"]

    def fg(model, variant):
        key = "|".join([model, "fresh", "HITL588", variant, "all"])
        return fresh["groups"][key]["metrics"]

    def tg(dataset, model, variant, floor):
        key = "|".join([dataset, model, variant, floor])
        return transfer["groups"][key]["metrics"]

    def fact(cohort, model, variant):
        key = "|".join([cohort, model, variant])
        return factor["groups"][key]["metrics"]

    # The transfer matrix uses the lower confidence floor only for UFBA.
    datasets = ["DENTEX", "AKUDENTAL", "UFBA425", "OPG250"]
    rows = []
    for name, label in MODELS:
        cells = []
        for dataset in datasets:
            floor = "lowfloor" if dataset == "UFBA425" else "original"
            cells.extend(f(tg(dataset, name, v, floor)["AP50"], 3)
                         for v in ["observed", "source_aspect"])
        rows.append([label, *cells])
    table("transfer_ap50",
          "model_policy DENTEX_observed DENTEX_source_aspect AKUDENTAL_observed "
          "AKUDENTAL_source_aspect UFBA_observed UFBA_source_aspect OPG_observed OPG_source_aspect",
          rows)

    rows = []
    for dataset in datasets:
        top4 = blind[dataset]["top4"]
        increment = controls["inventory_ranking_increment"][dataset]["mean"]
        rows.append([dataset.replace("UFBA425", "UFBA").replace("OPG250", "OPG"),
                     f(top4["model"], 3), f(top4["source_prior_given_same_draft"], 3),
                     f(increment, 3)])
    table("inventory_top4", "cohort model source_prior_given_same_draft increment", rows)

    # Paired mean recall differences in percentage points, with Holm-adjusted p values.
    rows = [[label, *interval(primary[key], 100), f(primary[key]["Holm_p"], 4)]
            for key, label in [
                ("geometry_effect", "Preserve minus stretch"),
                ("source_only_square_repair", "Source restore minus stretch"),
                ("augmentation_interaction", "Training gap reduction"),
            ]]
    table("hitl_primary_contrasts",
          "contrast recall_change_pp ci95_lower_pp ci95_upper_pp holm_p", rows)

    trained = [
        ("geometry_control_last", "Matched control"),
        ("geometry_anisotropic_last", "Anisotropic"),
    ]
    fresh_names = MODELS[:2] + [
        ("enum_fasterrcnn_seed144", "R-CNN stock"),
        ("enum_fasterrcnn_longside1024", "R-CNN long1024"),
    ] + trained
    for metric in ["correct_numbered_matches", "numbered_recall", "spatial_recall",
                   "numbered_precision", "AP50", "AP50_95"]:
        rows = [[label, *[f(fg(name, v)[metric], 3) for v in VARIANTS]]
                for name, label in fresh_names]
        table("hitl_" + metric.lower(),
              "model_policy native preserve512 stretch512 oracle_restore512 "
              "source_restore512 degradation_control", rows)

    rows = [[seed[-2:], *interval(r["gap_reduction"], 100), *interval(r["native_change"], 100)]
            for seed, r in controls["training_seeds"].items()]
    table("hitl_training_seeds",
          "seed_suffix gap_reduction_pp gap_ci95_lower_pp gap_ci95_upper_pp "
          "native_change_pp native_ci95_lower_pp native_ci95_upper_pp", rows)

    # Both factorial and padding tables report correct numbered matches per case.
    detectors = MODELS + [("rcnn_long1600", "R-CNN long1600")]
    variants = ["native", "preserve_512", "stretch_512", "preserve_1024", "stretch_1024"]
    metric = "correct_numbered_matches"
    for cohort in ["dev", "hitl"]:
        rows = [[label, *[f(fact(cohort, name, v)[metric], 3) for v in variants]]
                for name, label in detectors + trained]
        table("factorial_" + cohort,
              "model_policy native preserve_512 stretch_512 preserve_1024 stretch_1024", rows)
        rows = []
        for name, label in detectors:
            prefix = cohort + "|" + name + "|"
            black = padding["groups"][prefix + "black"]["metrics"][metric]
            mean = padding["groups"][prefix + "mean"]["metrics"][metric]
            change = padding["paired_padding_minus_native"][prefix + "black"][metric]
            rows.append([label, f(fact(cohort, name, "native")[metric]),
                         f(black), f(mean), *interval(change)])
        table("native_padding_" + cohort,
              "model_policy native black_pad mean_pad black_minus_native ci95_lower ci95_upper",
              rows)

    for floor, suffix in [("lowfloor", "0.001"), ("original", "0.05")]:
        rows = [[label, *[f(tg("UFBA425", name, v, floor)[m], 3)
                          for v in ["observed", "source_aspect"] for m in ["AP50", "AP50_95"]]]
                for name, label in MODELS]
        table("ufba_ap_floor_" + suffix,
              "model_policy observed_ap50 observed_ap50_95 source_aspect_ap50 source_aspect_ap50_95",
              rows)

    rows = []
    for key, r in rank["contrasts"].items():
        contrast, pipeline = key.split("|")
        contrast = (contrast.replace("enum_yolo11s_seed111", "YOLO11")
                    .replace("enum_yolov8s_seed122", "YOLOv8")
                    .replace("rcnn_stock", "stock").replace("rcnn_long1024", "long1024"))
        rows.append([contrast, pipeline, f(r["point"], 3),
                     *[f(x, 3) for x in r["ci95"]], *[f(x, 3) for x in r["ci_family8"]]])
    table("ufba_ap50_contrasts",
          "contrast pipeline difference ci95_lower ci95_upper bonferroni_lower bonferroni_upper",
          rows)


if __name__ == "__main__":
    main()
