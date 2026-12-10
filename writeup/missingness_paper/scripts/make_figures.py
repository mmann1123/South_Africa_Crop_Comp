"""Populate writeup/missingness_paper/figures/ from an explicit manifest.

The folder used to be a symlink to the shared writeup/figures/, which still holds the zero-fill
figures of the CEA version. It is now a real directory holding only (a) fill-independent figures
copied by name from writeup/figures/ (study area, EDA, architecture diagrams, phenology) and
(b) figures regenerated from the filled predictions in experiments/missingness/figures/.
figures/manifest.lock records source and sha256 for every copy; check_provenance.py refuses any
\\includegraphics that is not in it.

Run: python scripts/make_figures.py [--check]
"""
import hashlib
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import sources as S  # noqa: E402
REPO = os.path.abspath(os.path.join(PAPER, "..", ".."))
FIG = os.path.join(PAPER, "figures")
LOCK = os.path.join(FIG, "manifest.lock")

SHARED = "writeup/figures"
MISS = "experiments/missingness/figures"
LOCAL = "writeup/missingness_paper/figures"
# destination name -> (source path relative to the repo, why it is safe to use)
MANIFEST = {
    "study_area_map.pdf": (f"{SHARED}/study_area_map.pdf", "fill-independent: field geometry"),
    "fields_count.pdf": (f"{SHARED}/fields_count.pdf", "fill-independent: label counts"),
    "avg_field_area.pdf": (f"{SHARED}/avg_field_area.pdf", "fill-independent: field areas"),
    "all_crops_boxplot.pdf": (f"{SHARED}/all_crops_boxplot.pdf", "fill-independent: training-region spectra"),
    "wheat_barley_boxplot.pdf": (f"{SHARED}/wheat_barley_boxplot.pdf", "fill-independent: training-region spectra"),
    "crop_phenology.pdf": (f"{SHARED}/crop_phenology.pdf", "fill-independent: training-region phenology"),
    "ltae_s.pdf": (f"{SHARED}/ltae_s.pdf", "architecture diagram"),
    "cnn_bilstm.pdf": (f"{SHARED}/cnn_bilstm.pdf", "architecture diagram"),
    "patch_model.pdf": (f"{SHARED}/patch_model.pdf", "architecture diagram"),
    "Example_patches.pdf": (f"{SHARED}/Example_patches.pdf", "illustration"),
    "Time_Series_Feature_Generation.pdf": (f"{SHARED}/Time_Series_Feature_Generation.pdf", "illustration"),
    "per_class_f1_filled.pdf": (f"{MISS}/per_class_f1_filled.pdf", "filled predictions (filled_rescoring.py)"),
    "sept_gap_error_map.pdf": (f"{MISS}/sept_gap_error_map.pdf", "published vs filled, mechanism figure (sept_gap_map.py)"),
    "holdout_error_maps_filled.pdf": (f"{MISS}/holdout_error_maps_filled.pdf", "every model on the training-median fill (sept_gap_map.py)"),
    "learning_curves.pdf": (f"{MISS}/learning_curves.pdf", "learning curves on the filled holdout (learning_curves/summarize.py)"),
    "flip_rate.pdf": (f"{MISS}/flip_rate.pdf", "flip rate zero vs median fill (flip_rate_figure.py)"),
    "month_injection.pdf": (f"{MISS}/month_injection.pdf", "month-by-month injection (month_injection.py)"),
    "attribution_september.pdf": (f"{MISS}/attribution_september.pdf", "integrated gradients at September (attribution.py)"),
    # generated in place by scripts/make_graphical_abstract.py from allowlisted CSVs; hashed, not copied
    "graphical_abstract.pdf": (f"{LOCAL}/graphical_abstract.pdf", "generated from table1_filled.csv and rank_correlations.csv (make_graphical_abstract.py)"),
    "rank_scatter.pdf": (f"{LOCAL}/rank_scatter.pdf", "generated from table1_filled.csv and rank_correlations.csv (make_rank_scatter.py)"),
    "rank_scatter.png": (f"{LOCAL}/rank_scatter.png", "PNG of the same (make_rank_scatter.py)"),
    "graphical_abstract.png": (f"{LOCAL}/graphical_abstract.png", "PNG of the same (make_graphical_abstract.py)"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(check):
    if os.path.islink(FIG):
        if check:
            sys.exit("figures/ is still a symlink; run without --check first")
        os.unlink(FIG)
        print("removed the symlink figures -> ../figures")
    os.makedirs(FIG, exist_ok=True)
    lock = json.load(open(LOCK)) if os.path.exists(LOCK) else {}
    bad = 0
    for dest, (src, why) in MANIFEST.items():
        sp, dp = os.path.join(REPO, src), os.path.join(FIG, dest)
        if not os.path.exists(sp):
            print(f"MISSING source {src}"); bad += 1; continue
        # in-place figures name their own generator; copied ones are registered by this script
        gen = re.search(r"\((make_\w+\.py)\)", why) if src.startswith(LOCAL) else None
        script = os.path.join(HERE, gen.group(1)) if gen else __file__
        if check:
            if not os.path.exists(dp) or dest not in lock or sha256(dp) != lock[dest]["sha256"]:
                print(f"STALE or unlocked {dest}"); bad += 1
            else:
                S.register_output(dp, script)
            continue
        if os.path.abspath(sp) != os.path.abspath(dp):
            shutil.copyfile(sp, dp)
        lock[dest] = {"source": src, "sha256": sha256(dp), "why": why}
        S.register_output(dp, script)
    if check:
        extra = sorted(f for f in os.listdir(FIG) if f not in MANIFEST and f != "manifest.lock")
        if extra:
            print(f"files in figures/ outside the manifest: {extra}"); bad += len(extra)
        print("figures OK" if not bad else f"{bad} figure problems")
        sys.exit(1 if bad else 0)
    json.dump(lock, open(LOCK, "w"), indent=1, sort_keys=True)
    print(f"copied {len(MANIFEST)} figures -> {FIG}; manifest.lock written")


if __name__ == "__main__":
    main("--check" in sys.argv)
