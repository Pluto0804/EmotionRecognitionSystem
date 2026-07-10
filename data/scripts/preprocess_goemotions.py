from __future__ import annotations

import csv
import json
import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def ensure_runtime_dependencies() -> None:
    missing: list[str] = []
    for package_name in ["pandas", "matplotlib"]:
        try:
            __import__(package_name)
        except ImportError:
            missing.append(package_name)
    if not missing:
        return

    if os.environ.get("GOEMOTIONS_RUNTIME_FALLBACK") == "1":
        print(
            "Missing dependencies: "
            + ", ".join(missing)
            + ". Please install them with: python -m pip install pandas matplotlib"
        )
        sys.exit(1)

    candidate_interpreters = [
        Path(r"D:\anaconda\python.exe"),
        Path.home()
        / r".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe",
    ]
    for interpreter in candidate_interpreters:
        if not interpreter.exists() or interpreter.resolve() == Path(sys.executable).resolve():
            continue
        print(f"Current Python is missing {missing}; rerunning with {interpreter}")
        env = os.environ.copy()
        env["GOEMOTIONS_RUNTIME_FALLBACK"] = "1"
        result = subprocess.run([str(interpreter), str(SCRIPT_PATH)], env=env, check=False)
        sys.exit(result.returncode)

    print(
        "Missing dependencies: "
        + ", ".join(missing)
        + ". Please install them with: python -m pip install pandas matplotlib"
    )
    sys.exit(1)


SCRIPT_PATH = Path(__file__).resolve()
ensure_runtime_dependencies()

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover
    print("Missing dependency: pandas. Please install it with: python -m pip install pandas")
    raise exc

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover
    print("Missing dependency: matplotlib. Please install it with: python -m pip install matplotlib")
    raise exc


PROJECT_ROOT = SCRIPT_PATH.parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "data"
LOG_DIR = OUTPUT_ROOT / "logs"
PROCESSED_DIR = OUTPUT_ROOT / "processed"
STATS_DIR = OUTPUT_ROOT / "stats"
FIGURES_DIR = OUTPUT_ROOT / "figures"
LOG_FILE = LOG_DIR / "preprocess_log.txt"

COMMON_GOEMOTIONS_LABELS = [
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
]


@dataclass
class SplitResult:
    name: str
    output_path: Path
    original_samples: int
    final_samples: int
    removed_empty: int
    removed_duplicates: int
    avg_label_count: float
    min_text_length: int
    max_text_length: int
    mean_text_length: float
    median_text_length: float


def ensure_output_dirs() -> None:
    for directory in [LOG_DIR, PROCESSED_DIR, STATS_DIR, FIGURES_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    ensure_output_dirs()
    logger = logging.getLogger("goemotions_preprocess")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def scan_candidate_files(logger: logging.Logger) -> dict[str, list[Path]]:
    allowed_suffixes = {".tsv", ".csv", ".json", ".txt"}
    candidates: dict[str, list[Path]] = {"tsv": [], "csv": [], "json": [], "txt": [], "zip": []}

    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if path.resolve() == LOG_FILE.resolve():
            continue
        generated_dirs = {PROCESSED_DIR.resolve(), STATS_DIR.resolve(), FIGURES_DIR.resolve(), LOG_DIR.resolve()}
        if any(parent in path.resolve().parents for parent in generated_dirs):
            continue
        suffix = path.suffix.lower()
        name = path.name.lower()
        parent_parts = {part.lower() for part in path.parts}

        if suffix == ".zip" and "goemotion" in name:
            candidates["zip"].append(path)
            continue
        if suffix not in allowed_suffixes:
            continue
        if "data" in parent_parts and PROJECT_ROOT.name.lower() not in parent_parts:
            pass

        score_terms = " ".join([name, str(path.parent).lower()])
        if any(term in score_terms for term in ["goemotion", "emotion", "train", "dev", "valid", "test", "mapping", "sentiment"]):
            candidates[suffix.lstrip(".")].append(path)

    logger.info("Scanned project root: %s", PROJECT_ROOT)
    for kind, paths in candidates.items():
        logger.info("Candidate %s files (%d): %s", kind, len(paths), [relative(p) for p in paths])
    return candidates


def read_json_mappings(json_files: list[Path], logger: logging.Logger) -> dict[str, Any]:
    mappings: dict[str, Any] = {}
    for path in json_files:
        try:
            with path.open("r", encoding="utf-8") as f:
                mappings[path.name] = json.load(f)
            logger.info("Loaded JSON mapping: %s", relative(path))
        except Exception as exc:
            logger.warning("Could not read JSON mapping %s: %s", relative(path), exc)
    return mappings


def select_emotions_file(txt_files: list[Path], logger: logging.Logger) -> Path | None:
    exact = [p for p in txt_files if p.name.lower() == "emotions.txt"]
    if exact:
        logger.info("Found emotions.txt and will use it as label source: %s", relative(exact[0]))
        return exact[0]
    likely = [p for p in txt_files if "emotion" in p.name.lower()]
    if likely:
        logger.info("Using likely emotion label file: %s", relative(likely[0]))
        return likely[0]
    logger.warning("No emotions.txt found. Will infer labels from data when possible.")
    return None


def load_emotion_labels(emotions_file: Path | None, logger: logging.Logger) -> list[str]:
    if emotions_file and emotions_file.exists():
        labels = [line.strip() for line in emotions_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        labels = [safe_label_name(label) for label in labels]
        logger.info("Loaded %d emotion labels from %s", len(labels), relative(emotions_file))
        return labels
    logger.warning("Falling back to built-in GoEmotions label list with %d labels.", len(COMMON_GOEMOTIONS_LABELS))
    return COMMON_GOEMOTIONS_LABELS.copy()


def select_official_splits(tsv_files: list[Path], csv_files: list[Path], logger: logging.Logger) -> dict[str, Path] | None:
    all_files = tsv_files + csv_files
    split_patterns = {
        "train": ["train"],
        "val": ["dev", "valid", "validation", "val"],
        "test": ["test"],
    }
    selected: dict[str, Path] = {}

    for split, patterns in split_patterns.items():
        matches = []
        for path in all_files:
            stem = path.stem.lower()
            if any(stem == pattern or pattern in stem for pattern in patterns):
                matches.append(path)
        if matches:
            matches.sort(key=lambda p: (0 if "goemotion" in str(p).lower() else 1, len(str(p))))
            selected[split] = matches[0]

    if {"train", "val", "test"}.issubset(selected):
        logger.info("Using official/pre-existing train/val/test split files: %s", {k: relative(v) for k, v in selected.items()})
        return selected
    logger.warning("Did not find a full official train/dev/test set. Found partial split files: %s", {k: relative(v) for k, v in selected.items()})
    return None


def read_table(path: Path, logger: logging.Logger) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".tsv":
        df = pd.read_csv(
            path,
            sep="\t",
            header=None,
            names=["text", "label_ids", "source_id"],
            dtype=str,
            quoting=csv.QUOTE_NONE,
            keep_default_na=False,
        )
    elif suffix == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    else:
        raise ValueError(f"Unsupported tabular file: {path}")

    logger.info("Read %s with shape %s and columns %s", relative(path), df.shape, list(df.columns))
    logger.info("First rows preview from %s: %s", relative(path), df.head(3).to_dict(orient="records"))
    return df


def infer_text_column(df: pd.DataFrame) -> str:
    lower = {str(col).lower(): col for col in df.columns}
    for name in ["text", "comment_text", "comment", "sentence", "content", "body"]:
        if name in lower:
            return lower[name]
    object_cols = list(df.columns)
    return max(object_cols, key=lambda col: df[col].astype(str).str.len().mean())


def infer_label_column(df: pd.DataFrame, labels: list[str]) -> str | None:
    lower = {str(col).lower(): col for col in df.columns}
    for name in ["label_ids", "labels", "label", "emotion", "emotions", "gold_label"]:
        if name in lower:
            return lower[name]
    label_set = set(labels)
    best_col = None
    best_score = -1
    for col in df.columns:
        values = df[col].astype(str).head(200)
        score = 0
        for value in values:
            tokens = parse_label_tokens(value)
            if tokens and all(token.isdigit() or token in label_set for token in tokens):
                score += 1
        if score > best_score:
            best_col = col
            best_score = score
    return best_col if best_score > 0 else None


def infer_id_column(df: pd.DataFrame) -> str | None:
    lower = {str(col).lower(): col for col in df.columns}
    for name in ["id", "source_id", "comment_id", "example_id"]:
        if name in lower:
            return lower[name]
    return None


def split_full_dataframe(df: pd.DataFrame, logger: logging.Logger) -> dict[str, pd.DataFrame]:
    shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    n = len(shuffled)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)
    logger.info("No official split was available. Created deterministic 80/10/10 train/val/test split.")
    return {
        "train": shuffled.iloc[:train_end].copy(),
        "val": shuffled.iloc[train_end:val_end].copy(),
        "test": shuffled.iloc[val_end:].copy(),
    }


def load_input_splits(candidates: dict[str, list[Path]], labels: list[str], logger: logging.Logger) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    selected_paths = select_official_splits(candidates["tsv"], candidates["csv"], logger)
    source_notes: dict[str, str] = {}
    if selected_paths:
        splits = {}
        for split, path in selected_paths.items():
            splits[split] = read_table(path, logger)
            source_notes[split] = relative(path)
        return splits, source_notes

    csv_candidates = [p for p in candidates["csv"] if "distribution" not in p.name.lower() and "summary" not in p.name.lower()]
    if csv_candidates:
        csv_candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
        full_path = csv_candidates[0]
        df = read_table(full_path, logger)
        splits = split_full_dataframe(df, logger)
        for split in splits:
            source_notes[split] = f"{relative(full_path)} (auto split)"
        return splits, source_notes

    raise RuntimeError("No usable train/dev/test TSV files or full CSV file could be found.")


def clean_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def parse_label_tokens(value: Any) -> list[str]:
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
            return [str(item).strip() for item in parsed if str(item).strip()]
        except Exception:
            pass
    return [token.strip().strip("'\"") for token in re.split(r"[,|;/\s]+", text) if token.strip().strip("'\"")]


def safe_label_name(label: str) -> str:
    cleaned = re.sub(r"\W+", "_", str(label).strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "unknown"


def labels_to_names(raw_value: Any, labels: list[str], logger: logging.Logger) -> tuple[str, str, int, set[str]]:
    tokens = parse_label_tokens(raw_value)
    label_names: list[str] = []
    normalized_ids: list[str] = []
    for token in tokens:
        if token.isdigit():
            idx = int(token)
            normalized_ids.append(str(idx))
            if 0 <= idx < len(labels):
                label_names.append(labels[idx])
            else:
                fallback = f"label_{idx}"
                logger.warning("Label id %s is outside known label range. Using %s.", idx, fallback)
                label_names.append(fallback)
        else:
            safe = safe_label_name(token)
            if safe not in labels:
                logger.warning("Inferred/unknown label name found in data: %s", safe)
            normalized_ids.append(safe)
            label_names.append(safe)

    unique_names = []
    seen = set()
    for label in label_names:
        if label not in seen:
            unique_names.append(label)
            seen.add(label)
    return ",".join(normalized_ids), ",".join(unique_names), len(unique_names), set(unique_names)


def normalize_split(split_name: str, df: pd.DataFrame, labels: list[str], logger: logging.Logger) -> tuple[pd.DataFrame, SplitResult]:
    original_samples = len(df)
    text_col = infer_text_column(df)
    label_col = infer_label_column(df, labels)
    id_col = infer_id_column(df)
    if label_col is None:
        raise RuntimeError(f"Could not infer label column for split {split_name}. Columns: {list(df.columns)}")

    logger.info("Split %s inferred columns: text=%s, labels=%s, id=%s", split_name, text_col, label_col, id_col)

    work = pd.DataFrame()
    if id_col:
        work["id"] = df[id_col].astype(str)
    else:
        work["id"] = [f"{split_name}_{i:06d}" for i in range(original_samples)]
    work["text"] = df[text_col].map(clean_text)
    work["label_ids_raw"] = df[label_col].astype(str)

    empty_mask = work["text"].eq("")
    removed_empty = int(empty_mask.sum())
    work = work.loc[~empty_mask].copy()

    before_dedup = len(work)
    work = work.drop_duplicates(subset=["text"], keep="first").copy()
    removed_duplicates = before_dedup - len(work)

    label_records = [labels_to_names(value, labels, logger) for value in work["label_ids_raw"]]
    work["label_ids"] = [record[0] for record in label_records]
    work["label_names"] = [record[1] for record in label_records]
    work["label_count"] = [record[2] for record in label_records]
    work["text_length"] = work["text"].str.len().astype(int)

    all_seen_labels = sorted({label for record in label_records for label in record[3]})
    for label in all_seen_labels:
        if label not in labels:
            labels.append(label)

    label_sets = [record[3] for record in label_records]
    for label in labels:
        work[label] = [1 if label in label_set else 0 for label_set in label_sets]

    final_cols = ["id", "text", "label_ids", "label_names", "label_count", "text_length"] + labels
    work = work[final_cols].reset_index(drop=True)

    result = SplitResult(
        name=split_name,
        output_path=PROCESSED_DIR / f"{split_name}.csv",
        original_samples=original_samples,
        final_samples=len(work),
        removed_empty=removed_empty,
        removed_duplicates=removed_duplicates,
        avg_label_count=float(work["label_count"].mean()) if len(work) else 0.0,
        min_text_length=int(work["text_length"].min()) if len(work) else 0,
        max_text_length=int(work["text_length"].max()) if len(work) else 0,
        mean_text_length=float(work["text_length"].mean()) if len(work) else 0.0,
        median_text_length=float(work["text_length"].median()) if len(work) else 0.0,
    )

    logger.info(
        "Split %s cleaned: original=%d, removed_empty=%d, removed_duplicates=%d, final=%d",
        split_name,
        result.original_samples,
        result.removed_empty,
        result.removed_duplicates,
        result.final_samples,
    )
    return work, result


def save_processed_splits(processed: dict[str, pd.DataFrame], results: list[SplitResult], logger: logging.Logger) -> None:
    for result in results:
        df = processed[result.name]
        df.to_csv(result.output_path, index=False, encoding="utf-8-sig")
        logger.info("Saved processed %s split to %s", result.name, relative(result.output_path))


def save_emotion_labels(labels: list[str], logger: logging.Logger) -> Path:
    output_path = STATS_DIR / "emotion_labels.csv"
    pd.DataFrame({"id": list(range(len(labels))), "label": labels}).to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("Saved emotion label list to %s", relative(output_path))
    return output_path


def save_split_summary(results: list[SplitResult], logger: logging.Logger) -> Path:
    output_path = STATS_DIR / "split_summary.csv"
    rows = [
        {
            "split": result.name,
            "original_samples": result.original_samples,
            "final_samples": result.final_samples,
            "removed_empty": result.removed_empty,
            "removed_duplicates": result.removed_duplicates,
            "avg_label_count": round(result.avg_label_count, 4),
            "min_text_length": result.min_text_length,
            "max_text_length": result.max_text_length,
            "mean_text_length": round(result.mean_text_length, 4),
            "median_text_length": round(result.median_text_length, 4),
        }
        for result in results
    ]
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("Saved split summary to %s", relative(output_path))
    return output_path


def save_label_distributions(processed: dict[str, pd.DataFrame], labels: list[str], logger: logging.Logger) -> list[Path]:
    output_paths = []
    for split, df in processed.items():
        denominator = len(df) if len(df) else 1
        rows = []
        for label in labels:
            count = int(df[label].sum()) if label in df.columns else 0
            rows.append({"label": label, "count": count, "percentage": round(count / denominator * 100, 4)})
        distribution = pd.DataFrame(rows).sort_values("count", ascending=False)
        output_path = STATS_DIR / f"label_distribution_{split}.csv"
        distribution.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info("Saved %s label distribution to %s", split, relative(output_path))
        output_paths.append(output_path)

        if len(distribution) >= 2 and distribution.iloc[-1]["count"] > 0:
            imbalance_ratio = distribution.iloc[0]["count"] / distribution.iloc[-1]["count"]
            if imbalance_ratio >= 10:
                logger.warning(
                    "Class imbalance warning for %s: max label count is %.2f times min nonzero label count.",
                    split,
                    imbalance_ratio,
                )
    return output_paths


def create_train_figures(train_df: pd.DataFrame, labels: list[str], logger: logging.Logger) -> list[Path]:
    output_paths: list[Path] = []
    if train_df.empty:
        logger.warning("Train split is empty. Skipping figures.")
        return output_paths

    plt.figure(figsize=(10, 6))
    plt.hist(train_df["text_length"], bins=50, color="#4C78A8", edgecolor="white")
    plt.title("Train Text Length Distribution")
    plt.xlabel("Text length")
    plt.ylabel("Sample count")
    plt.tight_layout()
    path = FIGURES_DIR / "train_text_length_distribution.png"
    plt.savefig(path, dpi=200)
    plt.close()
    output_paths.append(path)

    counts = train_df[labels].sum().sort_values(ascending=False)
    plt.figure(figsize=(12, 8))
    counts.plot(kind="bar", color="#59A14F")
    plt.title("Train Emotion Label Distribution")
    plt.xlabel("Emotion label")
    plt.ylabel("Occurrences")
    plt.xticks(rotation=60, ha="right")
    plt.tight_layout()
    path = FIGURES_DIR / "train_label_distribution.png"
    plt.savefig(path, dpi=200)
    plt.close()
    output_paths.append(path)

    label_count_counts = train_df["label_count"].value_counts().sort_index()
    plt.figure(figsize=(8, 5))
    label_count_counts.plot(kind="bar", color="#F28E2B")
    plt.title("Train Labels Per Text Distribution")
    plt.xlabel("Number of labels")
    plt.ylabel("Sample count")
    plt.tight_layout()
    path = FIGURES_DIR / "train_label_count_distribution.png"
    plt.savefig(path, dpi=200)
    plt.close()
    output_paths.append(path)

    for output_path in output_paths:
        logger.info("Saved figure to %s", relative(output_path))
    return output_paths


def main() -> None:
    logger = setup_logging()
    generated_files: list[Path] = []
    logger.info("Starting GoEmotions preprocessing.")
    logger.info("Python executable: %s", sys.executable)
    logger.info("Project root: %s", PROJECT_ROOT)
    logger.info("Output root: %s", OUTPUT_ROOT)

    try:
        candidates = scan_candidate_files(logger)
        mappings = read_json_mappings(candidates["json"], logger)
        logger.info("JSON mapping files loaded: %s", list(mappings.keys()))

        emotions_file = select_emotions_file(candidates["txt"], logger)
        labels = load_emotion_labels(emotions_file, logger)
        input_splits, source_notes = load_input_splits(candidates, labels, logger)
        logger.info("Input split sources: %s", source_notes)

        processed: dict[str, pd.DataFrame] = {}
        results: list[SplitResult] = []
        for split_name in ["train", "val", "test"]:
            df, result = normalize_split(split_name, input_splits[split_name], labels, logger)
            processed[split_name] = df
            results.append(result)

        save_processed_splits(processed, results, logger)
        generated_files.extend(result.output_path for result in results)
        generated_files.append(save_emotion_labels(labels, logger))
        generated_files.append(save_split_summary(results, logger))
        generated_files.extend(save_label_distributions(processed, labels, logger))
        generated_files.extend(create_train_figures(processed["train"], labels, logger))
        generated_files.append(LOG_FILE)

        logger.info("Final summary:")
        for result in results:
            logger.info(
                "%s: original=%d, final=%d, avg_label_count=%.4f, text_length[min=%d, max=%d, mean=%.4f, median=%.4f]",
                result.name,
                result.original_samples,
                result.final_samples,
                result.avg_label_count,
                result.min_text_length,
                result.max_text_length,
                result.mean_text_length,
                result.median_text_length,
            )
        logger.info("Total label count: %d", len(labels))
        logger.info("Generated files:")
        for path in generated_files:
            logger.info("- %s", relative(path))
        logger.info("GoEmotions preprocessing completed successfully.")
    except Exception:
        logger.exception("Preprocessing failed.")
        raise


if __name__ == "__main__":
    main()
