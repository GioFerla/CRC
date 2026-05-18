
import argparse
import json
import sys
import shutil
import urllib.request
import lzma
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

RAW_URL = "https://raw.githubusercontent.com/microsud/dysbiosisR/master/data/WirbelJ_2018.rda"

LABEL_CANDIDATES = {
    "disease",
    "status",
    "study_condition",
    "condition",
    "diagnosis",
    "phenotype",
    "group",
    "class",
    "label",
}

ID_CANDIDATES = {
    "sample",
    "sample_id",
    "sampleid",
    "subject",
    "subject_id",
    "subjectid",
}


def normalize_name(value: str) -> str:
    return str(value).strip().lower().replace(" ", "_")


def resolve_column(df: pd.DataFrame, requested: Optional[str]):
    if requested is None:
        return None
    if requested in df.columns:
        return requested
    requested_norm = normalize_name(requested)
    for col in df.columns:
        if normalize_name(col) == requested_norm:
            return col
    return None


def download_rda(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[download] File exists, skipping: {dest}")
        return
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] Fetching: {url}")
    try:
        with urllib.request.urlopen(url) as resp, open(tmp_path, "wb") as handle:
            shutil.copyfileobj(resp, handle)
        tmp_path.replace(dest)
        print(f"[download] Saved to: {dest}")
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def load_rda(path: Path) -> dict:
    actual_path = maybe_decompress_xz(path)
    try:
        import pyreadr

        result = pyreadr.read_r(str(actual_path))
        dfs = {}
        for key, obj in result.items():
            if isinstance(obj, pd.DataFrame):
                name = "unnamed" if key is None else str(key)
                dfs[name] = obj
        if not dfs:
            raise ValueError("No DataFrame objects found in the RDA file.")
        return dfs
    except Exception as exc:
        print(f"[data] pyreadr failed: {exc}")
        with suppress_native_stderr():
            return load_rda_with_rpy2(actual_path)


@contextmanager
def suppress_native_stderr():
    try:
        stderr_fd = sys.stderr.fileno()
        saved_fd = os.dup(stderr_fd)
    except Exception:
        yield
        return

    try:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            os.dup2(devnull.fileno(), stderr_fd)
            yield
    finally:
        os.dup2(saved_fd, stderr_fd)
        os.close(saved_fd)


def load_rda_with_rpy2(path: Path) -> dict:
    ensure_r_home()
    try:
        import rpy2.robjects as ro
        from rpy2.robjects import pandas2ri
        from rpy2.robjects.conversion import localconverter
        from rpy2.robjects import default_converter
    except Exception as exc:
        raise RuntimeError(
            "pyreadr could not parse the RDA (likely a phyloseq object). "
            "Install R and rpy2 to extract it, or provide a CSV export."
        ) from exc

    ro.r("suppressPackageStartupMessages(library(phyloseq))")
    obj_names = ro.r["load"](str(path))
    if len(obj_names) == 0:
        raise ValueError("No objects found in the RDA file.")
    obj_name = str(obj_names[0])
    ro.globalenv["ps"] = ro.globalenv[obj_name]

    ro.r(
        """
        if (taxa_are_rows(ps)) {
          otu_df <- as.data.frame(t(otu_table(ps)))
        } else {
          otu_df <- as.data.frame(otu_table(ps))
        }
        meta_df <- as.data.frame(sample_data(ps))
        otu_df$sample_id <- rownames(otu_df)
        meta_df$sample_id <- rownames(meta_df)
        """
    )

    raw_otu = ro.r["otu_df"]
    raw_meta = ro.r["meta_df"]
    with localconverter(default_converter + pandas2ri.converter):
        otu_df = raw_otu if isinstance(raw_otu, pd.DataFrame) else pandas2ri.rpy2py(raw_otu)
        meta_df = raw_meta if isinstance(raw_meta, pd.DataFrame) else pandas2ri.rpy2py(raw_meta)

    if not isinstance(otu_df, pd.DataFrame):
        otu_df = pd.DataFrame(otu_df)
    if not isinstance(meta_df, pd.DataFrame):
        meta_df = pd.DataFrame(meta_df)
    if meta_df.shape[0] < meta_df.shape[1] and meta_df.shape[1] == otu_df.shape[0]:
        meta_df = meta_df.transpose()
    if "sample_id" not in meta_df.columns:
        meta_df = meta_df.copy()
        meta_df["sample_id"] = meta_df.index
    return {"features": otu_df, "metadata": meta_df}


def ensure_r_home() -> None:
    if os.environ.get("R_HOME"):
        return

    candidates = []
    rscript = shutil.which("Rscript")
    if rscript:
        candidates.append(Path(rscript))

    for base in ["C:/Program Files/R", "C:/Program Files (x86)/R"]:
        base_path = Path(base)
        if not base_path.exists():
            continue
        for path in base_path.glob("R-*/bin/Rscript.exe"):
            candidates.append(path)

    for cand in candidates:
        try:
            output = subprocess.check_output(
                [str(cand), "-e", "cat(R.home())"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if output:
                os.environ["R_HOME"] = output
                r_bin = Path(output) / "bin" / "x64"
                if r_bin.exists():
                    current = os.environ.get("PATH", "")
                    if str(r_bin) not in current:
                        os.environ["PATH"] = f"{r_bin};{current}"
                return
        except Exception:
            continue


def maybe_decompress_xz(path: Path) -> Path:
    if not path.exists():
        return path
    with open(path, "rb") as handle:
        magic = handle.read(6)
    if magic != b"\xfd7zXZ\x00":
        return path

    unpacked = path.with_suffix(path.suffix + ".unpacked")
    if unpacked.exists() and unpacked.stat().st_mtime >= path.stat().st_mtime:
        return unpacked

    print(f"[data] Detected XZ-compressed RDA, unpacking to: {unpacked}")
    with lzma.open(path, "rb") as src, open(unpacked, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return unpacked


def find_label_col(df: pd.DataFrame, label_col: Optional[str]) -> Optional[str]:
    requested = resolve_column(df, label_col)
    if requested is not None:
        return requested
    for col in df.columns:
        if normalize_name(col) in LABEL_CANDIDATES:
            return col
    return None


def choose_feature_df(dfs: dict) -> str:
    best_name = None
    best_score = (-1, -1, -1)
    for name, df in dfs.items():
        numeric_cols = df.select_dtypes(include=[np.number]).shape[1]
        score = (numeric_cols, df.shape[1], df.shape[0])
        if score > best_score:
            best_score = score
            best_name = name
    return best_name


def find_merge_key(
    features: pd.DataFrame, meta: pd.DataFrame, id_col: Optional[str]
) -> Tuple[Optional[str], Optional[str]]:
    requested_feature_col = resolve_column(features, id_col)
    requested_meta_col = resolve_column(meta, id_col)
    if requested_feature_col is not None and requested_meta_col is not None:
        return (requested_feature_col, requested_meta_col), "column"
    if requested_meta_col is not None and overlap_count(features.index, meta[requested_meta_col]) > 0:
        return requested_meta_col, "left_index_right_column"
    if features.index.equals(meta.index):
        return None, "index"

    common = set(features.columns) & set(meta.columns)
    if common:
        for cand in ID_CANDIDATES:
            for col in common:
                if normalize_name(col) == cand and overlap_count(features[col], meta[col]) > 0:
                    return (col, col), "column"
        scored_common = [
            (overlap_count(features[col], meta[col]), normalize_name(col), col)
            for col in common
        ]
        scored_common = [item for item in scored_common if item[0] > 0]
        if scored_common:
            scored_common.sort(key=lambda item: (-item[0], item[1]))
            return (scored_common[0][2], scored_common[0][2]), "column"
    scored_meta_cols = [
        (overlap_count(features.index, meta[col]), normalize_name(col), col)
        for col in meta.columns
    ]
    scored_meta_cols = [item for item in scored_meta_cols if item[0] > 0]
    if scored_meta_cols:
        scored_meta_cols.sort(key=lambda item: (-item[0], item[1]))
        return scored_meta_cols[0][2], "left_index_right_column"
    return None, None


def overlap_count(left, right) -> int:
    left_values = set(
        pd.Series(left).dropna().astype(str).str.strip().loc[lambda s: s != ""]
    )
    if not left_values:
        return 0
    right_values = set(
        pd.Series(right).dropna().astype(str).str.strip().loc[lambda s: s != ""]
    )
    return len(left_values & right_values)


def build_dataframe(
    dfs: dict,
    label_col: Optional[str],
    id_col: Optional[str],
    pos_label: str,
    neg_label: str,
) -> Tuple[pd.DataFrame, str]:
    if len(dfs) == 1:
        df = next(iter(dfs.values()))
        detected = find_label_col(df, label_col)
        if not detected:
            detected = find_label_col_by_values(df, pos_label, neg_label)
        if not detected:
            raise ValueError("Label column not found. Use --label-col.")
        return df, detected

    meta_name = None
    meta_label = None
    for name, df in dfs.items():
        detected = find_label_col(df, label_col)
        if not detected:
            detected = find_label_col_by_values(df, pos_label, neg_label)
        if detected:
            meta_name = name
            meta_label = detected
            break

    if meta_name is None:
        df = dfs[choose_feature_df(dfs)]
        detected = find_label_col(df, label_col)
        if not detected:
            detected = find_label_col_by_values(df, pos_label, neg_label)
        if not detected:
            raise ValueError("Label column not found in any object. Use --label-col.")
        return df, detected

    meta_df = dfs[meta_name]
    feature_name = choose_feature_df(dfs)
    feature_df = dfs[feature_name]

    if feature_name == meta_name:
        return meta_df, meta_label

    key, key_type = find_merge_key(feature_df, meta_df, id_col)

    # Join metadata labels with features using index or a shared ID column.
    if key_type == "index":
        merged = feature_df.join(meta_df[[meta_label]], how="inner")
        return merged, meta_label
    if key_type == "column":
        left_key, right_key = key
        left = feature_df.copy()
        right = meta_df[[right_key, meta_label]].copy()
        left[left_key] = left[left_key].astype(str).str.strip()
        right[right_key] = right[right_key].astype(str).str.strip()
        merged = left.merge(right, left_on=left_key, right_on=right_key, how="inner")
        return merged, meta_label
    if key_type == "left_index_right_column":
        left_join_key = "__feature_index__"
        while left_join_key in feature_df.columns:
            left_join_key = f"_{left_join_key}"
        left = feature_df.copy()
        left[left_join_key] = feature_df.index.astype(str).str.strip()
        right = meta_df[[key, meta_label]].copy()
        right[key] = right[key].astype(str).str.strip()
        merged = left.merge(right, left_on=left_join_key, right_on=key, how="inner")
        merged = merged.drop(columns=[left_join_key, key], errors="ignore")
        return merged, meta_label

    raise ValueError("Could not find a join key. Use --id-col to specify it.")


def map_labels(series: pd.Series, pos_label: str, neg_label: str) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        values = set(series.dropna().unique().tolist())
        if values.issubset({0, 1}):
            if series.isna().any():
                raise ValueError("Label column contains NaN values.")
            return series.astype(int)
    norm = series.astype(str).str.strip().str.lower()
    pos_set, neg_set = build_label_sets(pos_label, neg_label)

    def encode(value: str) -> float:
        if value in pos_set:
            return 1
        if value in neg_set:
            return 0
        return np.nan

    mapped = norm.map(encode)
    if mapped.isna().any():
        unknown = sorted(set(norm[mapped.isna()].unique()))
        preview = ", ".join(unknown[:10])
        raise ValueError(
            f"Unmapped labels: {preview}. Use --positive-label/--negative-label."
        )
    return mapped.astype(int)


def build_label_sets(pos_label: str, neg_label: str) -> tuple[set, set]:
    pos_set = {
        "crc",
        "cancer",
        "case",
        "tumor",
        "carcinoma",
        "adenocarcinoma",
        "colorectal_cancer",
        "colorectal cancer",
    }
    neg_set = {
        "healthy",
        "control",
        "normal",
        "noncancer",
        "non-cancer",
        "no_crc",
    }
    if pos_label:
        pos_set.add(pos_label.strip().lower())
    if neg_label:
        neg_set.add(neg_label.strip().lower())
    return pos_set, neg_set


def find_label_col_by_values(
    df: pd.DataFrame, pos_label: str, neg_label: str
) -> Optional[str]:
    pos_set, neg_set = build_label_sets(pos_label, neg_label)
    exact_pos = pos_label.strip().lower() if pos_label else None
    exact_neg = neg_label.strip().lower() if neg_label else None
    candidates = []
    for col in df.columns:
        series = df[col]
        is_categorical = isinstance(series.dtype, pd.CategoricalDtype)
        if not pd.api.types.is_object_dtype(series) and not is_categorical:
            continue
        values = series.dropna().astype(str).str.strip().str.lower().unique().tolist()
        if len(values) == 0 or len(values) > 20:
            continue
        if any(v in pos_set for v in values) and any(v in neg_set for v in values):
            exact_matches = int(exact_pos in values) + int(exact_neg in values)
            candidates.append((exact_matches, col))
    if not candidates:
        return None
    candidates.sort(key=lambda item: -item[0])
    return candidates[0][1]


def prepare_features(
    df: pd.DataFrame, label_col: str, prevalence_cutoff: float
) -> tuple[pd.DataFrame, pd.Series]:
    y_raw = df[label_col]
    X = df.drop(columns=[label_col], errors="ignore")
    X = X.select_dtypes(include=[np.number])
    if X.shape[0] == 0:
        raise ValueError("No samples available after joining features and metadata.")
    if X.shape[1] == 0:
        raise ValueError("No numeric feature columns found.")
    X = X.astype(np.float32)
    prevalence = (X > 0).sum(axis=0) / float(X.shape[0])
    X = X.loc[:, prevalence >= prevalence_cutoff]
    if X.shape[1] == 0:
        raise ValueError("All features removed by prevalence filtering.")
    X = np.log1p(X)
    return X, y_raw


def maybe_make_sparse(X: pd.DataFrame, allow_sparse: bool, threshold: float):
    if not allow_sparse:
        return X.values, False
    nonzero = (X != 0).sum().sum()
    density = nonzero / float(X.shape[0] * X.shape[1])
    if density <= threshold:
        from scipy import sparse

        return sparse.csr_matrix(X.values), True
    return X.values, False


def build_model(name: str, seed: int):
    if name == "logistic":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(
            solver="saga",
            max_iter=5000,
            class_weight="balanced",
            random_state=seed,
        )
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=1,
            random_state=seed,
        )
    raise ValueError("Unsupported model. Use logistic or rf.")


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def configure_matplotlib(output_dir: Path) -> None:
    mpl_config_dir = output_dir / ".matplotlib"
    ensure_output_dir(mpl_config_dir)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_dir))


def save_metrics(output_dir: Path, payload: dict) -> None:
    ensure_output_dir(output_dir)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    with open(output_dir / "metrics.txt", "w", encoding="utf-8") as handle:
        for key, value in payload.items():
            handle.write(f"{key}: {value}\n")


def plot_roc(output_dir: Path, fpr, tpr) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    ensure_output_dir(output_dir)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close()


def run_shap(
    model,
    X_train,
    X_test,
    feature_names,
    output_dir: Path,
    model_name: str,
    max_rows: int,
) -> None:
    try:
        import shap
    except Exception:
        print("[shap] SHAP not available, skipping.")
        return

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    ensure_output_dir(output_dir)

    train_rows = min(max_rows, X_train.shape[0])
    test_rows = min(max_rows, X_test.shape[0])
    X_train_sample = X_train[:train_rows]
    X_test_sample = X_test[:test_rows]

    if hasattr(X_train_sample, "toarray"):
        X_train_sample = X_train_sample.toarray()
    if hasattr(X_test_sample, "toarray"):
        X_test_sample = X_test_sample.toarray()

    if model_name == "rf":
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    else:
        explainer = shap.LinearExplainer(
            model, X_train_sample, feature_perturbation="interventional"
        )
        shap_values = explainer.shap_values(X_test_sample)

    shap.summary_plot(
        shap_values, X_test_sample, feature_names=feature_names, show=False
    )
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary.png", dpi=150)
    plt.close()

    mean_abs = np.abs(shap_values).mean(axis=0)
    ranking = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": mean_abs}
    ).sort_values("mean_abs_shap", ascending=False)
    ranking.to_csv(output_dir / "shap_top_features.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CRC vs Healthy classifier using WirbelJ_2018"
    )
    parser.add_argument("--data-dir", default="data", help="Data folder")
    parser.add_argument(
        "--rda-path", default=None, help="Path to WirbelJ_2018.rda"
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--url", default=RAW_URL)
    parser.add_argument("--label-col", default=None)
    parser.add_argument("--id-col", default=None)
    parser.add_argument("--positive-label", default="CRC")
    parser.add_argument("--negative-label", default="Healthy")
    parser.add_argument("--prevalence-cutoff", type=float, default=0.05)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", choices=["logistic", "rf"], default="logistic")
    parser.add_argument("--smote", action="store_true")
    parser.add_argument("--no-shap", action="store_true")
    parser.add_argument("--max-shap-rows", type=int, default=300)
    parser.add_argument("--no-sparse", action="store_true")
    parser.add_argument("--sparse-threshold", type=float, default=0.1)
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    configure_matplotlib(output_dir)

    if args.rda_path:
        rda_path = Path(args.rda_path)
    else:
        rda_path = data_dir / "WirbelJ_2018.rda"

    if args.download:
        download_rda(args.url, rda_path)

    if not rda_path.exists():
        raise FileNotFoundError(
            f"RDA file not found at {rda_path}. Use --download or --rda-path."
        )

    dfs = load_rda(rda_path)
    print(f"[data] Objects found: {list(dfs.keys())}")

    df, label_col = build_dataframe(
        dfs, args.label_col, args.id_col, args.positive_label, args.negative_label
    )
    print(f"[data] Using label column: {label_col}")
    print(f"[data] Data shape: {df.shape}")

    X, y_raw = prepare_features(df, label_col, args.prevalence_cutoff)
    y = map_labels(y_raw, args.positive_label, args.negative_label)
    print("[data] Label distribution:")
    print(y.value_counts())

    feature_names = X.columns.tolist()
    allow_sparse = not args.no_sparse
    X_matrix, is_sparse = maybe_make_sparse(X, allow_sparse, args.sparse_threshold)
    del X
    print(f"[data] Features after filtering: {len(feature_names)}")
    print(f"[data] Sparse matrix: {is_sparse}")

    from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate

    X_train, X_test, y_train, y_test = train_test_split(
        X_matrix,
        y,
        stratify=y,
        test_size=args.test_size,
        random_state=args.seed,
    )

    if args.smote:
        if is_sparse:
            print("[smote] Sparse matrix detected, skipping SMOTE.")
        else:
            from imblearn.over_sampling import SMOTE

            smote = SMOTE(random_state=args.seed)
            X_train, y_train = smote.fit_resample(X_train, y_train)

    if args.model == "rf" and is_sparse:
        print("[model] RandomForest does not support sparse matrix.")
        print("[model] Re-run with --no-sparse or use --model logistic.")
        sys.exit(1)

    model = build_model(args.model, args.seed)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    scoring = {"roc_auc": "roc_auc", "f1": "f1", "pr_auc": "average_precision"}
    cv_scores = cross_validate(
        model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)

    from sklearn.metrics import (
        classification_report,
        roc_auc_score,
        average_precision_score,
        roc_curve,
        confusion_matrix,
    )

    report = classification_report(y_test, y_pred, digits=4)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred).tolist()

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plot_roc(output_dir, fpr, tpr)

    metrics_payload = {
        "model": args.model,
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "cv_roc_auc_mean": float(np.mean(cv_scores["test_roc_auc"])),
        "cv_f1_mean": float(np.mean(cv_scores["test_f1"])),
        "cv_pr_auc_mean": float(np.mean(cv_scores["test_pr_auc"])),
        "confusion_matrix": cm,
        "classification_report": report,
        "features": len(feature_names),
        "samples": int(len(y)),
    }

    save_metrics(output_dir, metrics_payload)
    print("[metrics] Saved to outputs/")

    if not args.no_shap:
        run_shap(
            model,
            X_train,
            X_test,
            feature_names,
            output_dir,
            args.model,
            args.max_shap_rows,
        )


if __name__ == "__main__":
    main()
