import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

LOG = []  # every decision is recorded here and saved at the end


def log(step, detail):
    LOG.append({"step": step, "detail": detail})
    print(f"[{step}] {detail}")


def snake(name):
    return re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower()).strip("_")


def load(path):
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
        log("load", "utf-8 failed, used latin-1")
    df.columns = [snake(c) for c in df.columns]
    log("load", f"{len(df)} rows x {df.shape[1]} columns")
    return df


def profile(df):
    print("\n--- PROFILE ---")
    print(df.dtypes.to_string())
    miss = df.isna().sum()
    pct = (miss / len(df) * 100).round(2)
    print("\nMissing values:")
    print(pd.DataFrame({"missing": miss, "pct": pct})[miss > 0].to_string() or "none")
    print("\nFull-row duplicates:", df.duplicated().sum())
    print("\nUnique values per column:")
    print(df.nunique().to_string())
    print()


def standardise_text(df):
    text_cols = df.select_dtypes(exclude=["number", "datetime", "bool"]).columns
    for c in text_cols:
        before = df[c].copy()
        df[c] = (
            df[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        )
        df[c] = df[c].replace(
            {"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "NULL": pd.NA, "N/A": pd.NA}
        )
        if any(k in c for k in ("name", "city", "state")):
            df[c] = df[c].str.title()
        changed = int((before.astype("string") != df[c]).fillna(False).sum())
        if changed:
            log("text", f"{c}: standardised {changed} values")
    return df


def fix_types(df):
    for c in df.columns:
        if "date" in c:
            df[c] = pd.to_datetime(df[c], errors="coerce")
            log("types", f"{c}: converted to datetime ({df[c].isna().sum()} unparseable)")
    if "postal_code" in df.columns:
        df["postal_code"] = (
            df["postal_code"]
            .astype("string")
            .str.replace(r"\.0$", "", regex=True)
            .str.zfill(5)
        )
        log("types", "postal_code kept as 5-digit text")
    return df


def handle_missing(df, key_cols=("order_id",), drop_col_threshold=0.6):
    keys = [k for k in key_cols if k in df.columns]
    if keys:
        n = len(df)
        df = df.dropna(subset=keys)
        if len(df) < n:
            log("missing", f"dropped {n - len(df)} rows with missing {keys}")
    for c in list(df.columns):
        share = df[c].isna().mean()
        if share > drop_col_threshold:
            df = df.drop(columns=[c])
            log("missing", f"dropped column {c} ({share:.0%} missing)")
    for c in df.columns:
        n = int(df[c].isna().sum())
        if n == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            med = df[c].median()
            df[c] = df[c].fillna(med)
            log("missing", f"{c}: filled {n} blanks with median {med:.2f}")
        elif pd.api.types.is_datetime64_any_dtype(df[c]):
            log("missing", f"{c}: {n} blank dates left as NaT (review manually)")
        else:
            df[c] = df[c].fillna("Unknown")
            log("missing", f"{c}: filled {n} blanks with 'Unknown'")
    return df


def drop_duplicates(df):
    n = len(df)
    df = df.drop_duplicates()
    log("duplicates", f"removed {n - len(df)} identical rows")
    subset = [c for c in ("order_id", "product_id") if c in df.columns]
    if len(subset) == 2:
        n = len(df)
        df = df.drop_duplicates(subset=subset, keep="first")
        log("duplicates", f"removed {n - len(df)} repeated order_id + product_id lines")
    return df


def flag_outliers(df, columns=None, k=1.5):
    """IQR rule: outside [Q1 - k*IQR, Q3 + k*IQR]. Flag and cap; never delete silently."""
    columns = columns or [
        c
        for c in df.select_dtypes(include=np.number).columns
        if not c.endswith("id") and df[c].nunique() > 10
    ]
    for c in columns:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - k * iqr, q3 + k * iqr
        mask = (df[c] < low) | (df[c] > high)
        df[f"{c}_outlier"] = mask
        df[f"{c}_capped"] = df[c].clip(low, high)
        log("outliers", f"{c}: {int(mask.sum())} outside [{low:.2f}, {high:.2f}] (flagged + capped copy)")
    return df


def validate(df):
    if {"order_date", "ship_date"} <= set(df.columns):
        bad = df["ship_date"] < df["order_date"]
        log("validate", f"{int(bad.sum())} rows ship before they are ordered")
        df["bad_dates"] = bad
    for c, rule in (("sales", lambda s: s < 0), ("quantity", lambda s: s <= 0)):
        if c in df.columns:
            log("validate", f"{c}: {int(rule(df[c]).sum())} impossible values")
    if "discount" in df.columns:
        log(
            "validate",
            f"discount outside 0-1: {int(((df['discount'] < 0) | (df['discount'] > 1)).sum())}",
        )
    return df


def main(path):
    path = Path(path)
    df = load(path)
    profile(df)
    df = standardise_text(df)
    df = fix_types(df)
    df = handle_missing(df)
    df = drop_duplicates(df)
    df = validate(df)
    df = flag_outliers(df)
    out_dir = path.resolve().parent.parent / "clean"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "superstore_clean.csv", index=False)
    pd.DataFrame(LOG).to_csv(out_dir / "cleaning_log.csv", index=False)
    log("save", f"{len(df)} rows saved to {out_dir / 'superstore_clean.csv'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/Sample - Superstore.csv")