"""Save each sweep cell's field-level holdout predictions so the cell can be re-scored on a different
holdout definition without retraining (the sweeps scored in-line until 2026-12-04; D-008).

Active only when SWEEP_PRED_DIR is set. Writes <dir>/<model>__f<fraction>__d<draw>.csv with columns
fid, pred (crop name), for every holdout field predicted, before any join with the labels."""
import os

import pandas as pd


def save_field_preds(model, fraction, draw, fids, preds):
    d = os.environ.get("SWEEP_PRED_DIR")
    if not d:
        return
    os.makedirs(d, exist_ok=True)
    pd.DataFrame({"fid": list(fids), "pred": list(preds)}).to_csv(
        os.path.join(d, f"{model}__f{float(fraction):.2f}__d{int(draw)}.csv"), index=False)
