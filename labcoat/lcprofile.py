"""Profile one data split into labcoat's profile CSV (vendored into <study>/labcoat/lcprofile.py).

    python labcoat/lcprofile.py data/train.csv --out experiments/e001/profile_train.csv
    python labcoat/lcprofile.py data/holdout.parquet --out experiments/e001/profile_holdout.csv --columns B2_09 B11_09

Output columns: column, n, n_missing, min, max, median, n_zero, n_sentinel.
CSV is read with the stdlib; parquet, feather and anything else go through pandas when it is installed.
Missing = empty string, NA, NaN, None, null. Sentinels counted: -9999, -999, -32768, 32767, 65535.
"""
import argparse
import csv
import math
import os
import sys

MISSING = {"", "na", "nan", "none", "null", "n/a"}
SENTINELS = {-9999.0, -999.0, -32768.0, 32767.0, 65535.0}


def _columns_stdlib(path, cols):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        keep = cols or r.fieldnames
        data = {c: [] for c in keep}
        for row in r:
            for c in keep:
                data[c].append(row.get(c))
    return data


def _columns_pandas(path, cols):
    import pandas as pd
    ext = os.path.splitext(path)[1].lower()
    reader = {".parquet": pd.read_parquet, ".feather": pd.read_feather, ".pkl": pd.read_pickle}.get(ext, pd.read_csv)
    df = reader(path, columns=cols) if reader is pd.read_parquet and cols else reader(path)
    if cols:
        df = df[cols]
    return {c: df[c].tolist() for c in df.columns}


def _val(x):
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return None if (isinstance(x, float) and math.isnan(x)) else float(x)
    s = str(x).strip()
    if s.lower() in MISSING:
        return None
    try:
        v = float(s)
        return None if math.isnan(v) else v
    except ValueError:
        return s


def profile(data):
    out = []
    for c, vals in data.items():
        vs = [_val(v) for v in vals]
        nums = sorted(v for v in vs if isinstance(v, float))
        miss = sum(v is None for v in vs)
        row = {"column": c, "n": len(vs), "n_missing": miss, "min": "", "max": "", "median": "",
               "n_zero": sum(v == 0.0 for v in nums), "n_sentinel": sum(v in SENTINELS for v in nums)}
        if nums:
            k = len(nums)
            row.update(min=nums[0], max=nums[-1],
                       median=nums[k // 2] if k % 2 else (nums[k // 2 - 1] + nums[k // 2]) / 2)
        out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--columns", nargs="*")
    a = ap.parse_args(argv)
    if a.data.lower().endswith(".csv"):
        data = _columns_stdlib(a.data, a.columns)
    else:
        try:
            data = _columns_pandas(a.data, a.columns)
        except ImportError:
            sys.exit("pandas is needed for non-CSV inputs; export the split to CSV or install pandas")
    rows = profile(data)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{a.out}: {len(rows)} columns profiled")


if __name__ == "__main__":
    main()
