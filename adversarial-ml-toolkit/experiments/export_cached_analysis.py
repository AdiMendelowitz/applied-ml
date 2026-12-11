"""Regenerate robustness_analysis.csv from the per-sample measurement caches.

Every row in that file is recomputed from cached predictions rather than copied, and four
measurements that were previously only printed are added: the unbounded attack, the
epsilon sweep, the full C&W distortion spread, and the class distribution of adversarial
predictions. The naturally trained model's attacked rows live in
experiments/results/robustness_table.csv and are out of scope here.

The default run writes nothing. It recomputes every row, compares against the committed
CSV, names which population the committed norm columns were averaged over, and reports
any cache file that no row consumes.

This module expects to live in the toolkit's experiments/ directory. Run from the
toolkit root:
    python -m experiments.export_cached_analysis
    python -m experiments.export_cached_analysis --write
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "pgd_at_30ep"
CACHE_DIR = RESULTS_DIR / "cache"
ANALYSIS_CSV = RESULTS_DIR / "robustness_analysis.csv"
CLASS_DIST_CSV = RESULTS_DIR / "adversarial_class_distribution.csv"

TRAIN_EPS = 8 / 255
SWEEP_SCALES = (0.25, 0.5, 1.0, 2.0)
Z = 1.959963984540054  # two-sided 95%
COMPARE_TOLERANCE = 1e-5

CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

METADATA_COLUMNS = ("device", "torch_version", "base_seed", "cudnn_deterministic")
CACHE_KEYS = frozenset({"preds", "labels", "linf", "l2"})

_CONSUMED: set[str] = set()


@dataclass(frozen=True)
class Measurement:
    """Per-sample outcome of one attack against one model."""

    preds: np.ndarray
    labels: np.ndarray
    linf: np.ndarray
    l2: np.ndarray

    @property
    def correct(self) -> np.ndarray:
        return self.preds == self.labels


@dataclass
class Row:
    """One line of robustness_analysis.csv."""

    model: str
    scope: str
    attack: str
    eps: str
    restarts: str
    n: int
    n_clean_correct: str
    n_success: str
    accuracy: float
    ci_low: float
    ci_high: float
    success_rate: str
    mean_linf_all: float
    mean_l2_all: float
    mean_linf_success: str
    mean_l2_success: str
    median_l2_success: str
    q1_l2_success: str
    q3_l2_success: str
    max_l2_success: str
    mcnemar_p: str
    device: str
    torch_version: str
    base_seed: str
    cudnn_deterministic: str


def load_measurement(name: str) -> Measurement:
    """Load one cache file, failing loudly if it is absent or malformed."""
    path = CACHE_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"cache file missing: {path}")

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(f"{path.name} holds {type(payload).__name__}, expected a dict of tensors")

    missing = CACHE_KEYS - payload.keys()
    if missing:
        raise ValueError(f"{path.name} is missing keys: {sorted(missing)}")

    arrays = {key: payload[key].numpy() for key in CACHE_KEYS}
    lengths = {key: array.shape[0] for key, array in arrays.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{path.name} has ragged arrays: {lengths}")

    _CONSUMED.add(name)
    return Measurement(**arrays)


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("total must be positive")
    p = successes / total
    denominator = 1 + Z * Z / total
    centre = (p + Z * Z / (2 * total)) / denominator
    half_width = Z * math.sqrt(p * (1 - p) / total + Z * Z / (4 * total * total)) / denominator
    return centre - half_width, centre + half_width


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts."""
    discordant = only_first + only_second
    if discordant == 0:
        return 1.0
    smaller = min(only_first, only_second)
    tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) * 0.5**discordant
    return min(1.0, 2 * tail)


def _fmt(value: float | None) -> str:
    return "" if value is None else repr(float(value))


def summarise(
    model: str,
    scope: str,
    attack: str,
    measurement: Measurement,
    metadata: dict[str, str],
    baseline: Measurement,
    eps: float | None = None,
    restarts: int | None = None,
    mcnemar_p: float | None = None,
) -> Row:
    """Reduce one measurement to a single CSV row.

    `baseline` supplies the clean-correct mask that defines the success denominator; a
    clean row passes itself, which yields a success rate of zero and records the
    attackable count. Distortion statistics are reported over successful attacks only,
    on the reasoning that a perturbation which failed to flip a label is not a
    distortion cost.
    """
    correct = measurement.correct
    total = correct.size
    accuracy = float(correct.mean())
    ci_low, ci_high = wilson_interval(int(correct.sum()), total)

    if baseline.correct.size != total:
        raise ValueError(f"{attack}: baseline size {baseline.correct.size} does not match {total}")
    attackable = baseline.correct
    clean_correct = int(attackable.sum())
    if clean_correct == 0:
        raise ValueError(f"{attack}: baseline has no correct samples, success rate undefined")
    success_mask = attackable & ~correct
    success_rate = float(success_mask.sum()) / clean_correct

    if success_mask.any():
        l2_success = measurement.l2[success_mask]
        q1, median, q3 = (float(q) for q in np.percentile(l2_success, (25, 50, 75)))
        success_stats: dict[str, float | int | None] = {
            "n_success": int(success_mask.sum()),
            "mean_linf_success": float(measurement.linf[success_mask].mean()),
            "mean_l2_success": float(l2_success.mean()),
            "median_l2_success": median,
            "q1_l2_success": q1,
            "q3_l2_success": q3,
            "max_l2_success": float(l2_success.max()),
        }
    else:
        success_stats = dict.fromkeys(
            (
                "n_success",
                "mean_linf_success",
                "mean_l2_success",
                "median_l2_success",
                "q1_l2_success",
                "q3_l2_success",
                "max_l2_success",
            ),
            None,
        )

    return Row(
        model=model,
        scope=scope,
        attack=attack,
        eps=_fmt(eps),
        restarts="" if restarts is None else str(restarts),
        n=total,
        n_clean_correct=str(clean_correct),
        n_success="" if success_stats["n_success"] is None else str(success_stats["n_success"]),
        accuracy=accuracy,
        ci_low=ci_low,
        ci_high=ci_high,
        success_rate=_fmt(success_rate),
        mean_linf_all=float(measurement.linf.mean()),
        mean_l2_all=float(measurement.l2.mean()),
        mean_linf_success=_fmt(success_stats["mean_linf_success"]),
        mean_l2_success=_fmt(success_stats["mean_l2_success"]),
        median_l2_success=_fmt(success_stats["median_l2_success"]),
        q1_l2_success=_fmt(success_stats["q1_l2_success"]),
        q3_l2_success=_fmt(success_stats["q3_l2_success"]),
        max_l2_success=_fmt(success_stats["max_l2_success"]),
        mcnemar_p=_fmt(mcnemar_p),
        **metadata,
    )


def read_metadata() -> dict[str, str]:
    """Carry the run metadata forward from the committed CSV.

    Device name, torch version, seed and the cuDNN flag are not stored in the caches,
    so they are inherited rather than invented. Every existing row must agree.
    """
    if not ANALYSIS_CSV.is_file():
        raise FileNotFoundError(f"cannot inherit metadata, {ANALYSIS_CSV} is absent")

    with ANALYSIS_CSV.open(newline="", encoding="utf-8") as handle:
        existing = list(csv.DictReader(handle))
    if not existing:
        raise ValueError(f"{ANALYSIS_CSV} has no data rows")

    metadata = {column: existing[0][column] for column in METADATA_COLUMNS}
    for row in existing[1:]:
        conflicting = {c: (metadata[c], row[c]) for c in METADATA_COLUMNS if row[c] != metadata[c]}
        if conflicting:
            raise ValueError(f"metadata is not uniform across rows: {conflicting}")
    return metadata


def build_rows(metadata: dict[str, str]) -> tuple[list[Row], Measurement, Measurement]:
    """Recompute every row from the caches, in the order they are written."""
    subset_clean = load_measurement("subset_clean.pt")
    natural_clean = load_measurement("subset_natural_clean.pt")
    full_clean = load_measurement("full_clean_10000.pt")

    pgd20_x1 = load_measurement("subset_pgd-20_x1.pt")
    pgd20_x10 = load_measurement("subset_pgd-20_x10.pt")
    pgd50_x1 = load_measurement("subset_pgd-50_x1.pt")
    pgd50_x10 = load_measurement("subset_pgd-50_x10.pt")

    attackable = subset_clean.correct
    pgd20_restart_p = mcnemar_exact(
        int((attackable & pgd20_x1.correct & ~pgd20_x10.correct).sum()),
        int((attackable & ~pgd20_x1.correct & pgd20_x10.correct).sum()),
    )
    pgd50_restart_p = mcnemar_exact(
        int((attackable & pgd50_x1.correct & ~pgd50_x10.correct).sum()),
        int((attackable & ~pgd50_x1.correct & pgd50_x10.correct).sum()),
    )

    rows = [
        summarise("natural", "subset", "none", natural_clean, metadata, natural_clean, restarts=1),
        summarise("pgd_at", "subset", "none", subset_clean, metadata, subset_clean, restarts=1),
        summarise(
            "pgd_at", "subset", "fgsm", load_measurement("subset_fgsm.pt"), metadata, subset_clean,
            eps=TRAIN_EPS, restarts=1,
        ),
        summarise(
            "pgd_at", "subset", "pgd-20 x1", pgd20_x1, metadata, subset_clean,
            eps=TRAIN_EPS, restarts=1,
        ),
        summarise(
            "pgd_at", "subset", "pgd-50 x1", pgd50_x1, metadata, subset_clean,
            eps=TRAIN_EPS, restarts=1,
        ),
        summarise(
            "pgd_at", "subset", "pgd-20 x10", pgd20_x10, metadata, subset_clean,
            eps=TRAIN_EPS, restarts=10, mcnemar_p=pgd20_restart_p,
        ),
        summarise(
            "pgd_at", "subset", "pgd-50 x10", pgd50_x10, metadata, subset_clean,
            eps=TRAIN_EPS, restarts=10, mcnemar_p=pgd50_restart_p,
        ),
        summarise(
            "pgd_at", "subset", "cw_l2", load_measurement("subset_cw_l2.pt"), metadata, subset_clean,
            restarts=1,
        ),
        summarise(
            "pgd_at", "subset", "pgd-20 transfer", load_measurement("subset_transfer.pt"), metadata, subset_clean,
            eps=TRAIN_EPS, restarts=10,
        ),
        summarise(
            "pgd_at", "subset", "pgd-50 unbounded", load_measurement("subset_unbounded.pt"), metadata, subset_clean,
            eps=1.0, restarts=1,
        ),
    ]

    sweep_at_training_eps: Row | None = None
    for scale in SWEEP_SCALES:
        sweep_row = summarise(
            "pgd_at", "subset", "pgd-20 x10 sweep", load_measurement(f"sweep_{round(scale * 8)}.pt"),
            metadata, subset_clean, eps=scale * TRAIN_EPS, restarts=10,
        )
        rows.append(sweep_row)
        if scale == 1.0:
            sweep_at_training_eps = sweep_row

    rows.append(summarise("pgd_at", "full_test", "none", full_clean, metadata, full_clean, restarts=1))
    rows.append(
        summarise(
            "pgd_at", "full_test", "pgd-20", load_measurement("full_pgd20_10000_x10.pt"), metadata, full_clean,
            eps=TRAIN_EPS, restarts=10,
        )
    )

    if sweep_at_training_eps is None:
        raise ValueError("SWEEP_SCALES must include 1.0 for the reproducibility check to run")
    reported = next(row for row in rows if row.attack == "pgd-20 x10")
    delta = abs(sweep_at_training_eps.accuracy - reported.accuracy)
    if delta >= 1e-12:
        raise ValueError(f"sweep at the training budget disagrees with the reported row by {delta:.3e}")

    return rows, subset_clean, pgd20_x10


def build_class_distribution(pgd20_x10: Measurement, subset_clean: Measurement) -> list[dict[str, object]]:
    """Predicted-class counts over the samples the strongest attack broke."""
    broken = subset_clean.correct & ~pgd20_x10.correct
    total = int(broken.sum())
    if total == 0:
        raise ValueError("no broken samples, class distribution is undefined")

    counts = np.bincount(pgd20_x10.preds[broken], minlength=len(CIFAR10_CLASSES))
    return [
        {"class_index": index, "class_name": name, "count": int(count), "share": float(count) / total}
        for index, (name, count) in enumerate(zip(CIFAR10_CLASSES, counts))
    ]


def report_unused_caches() -> int:
    """Name every cache file no row consumed. Returns the count.

    An unconsumed cache is a measurement that exists on disk and appears in no results
    file, which is the failure this script was written to correct.
    """
    on_disk = {path.name for path in CACHE_DIR.glob("*.pt")}
    unused = sorted(on_disk - _CONSUMED)
    for name in unused:
        print(f"UNUSED CACHE (no row consumes it): {name}")
    return len(unused)


def _report_norm_convention(key: tuple[str, str, str], column: str, committed: float, over_all: float,
                            over_success: str) -> bool:
    """Name which population the committed norm matches. Returns True on a mismatch."""
    matches_all = abs(committed - over_all) <= COMPARE_TOLERANCE
    matches_success = over_success != "" and abs(committed - float(over_success)) <= COMPARE_TOLERANCE
    if matches_all and matches_success:
        verdict = "indistinguishable"
    elif matches_all:
        verdict = "all samples"
    elif matches_success:
        verdict = "successful attacks only"
    else:
        verdict = "NEITHER"
    print(f"{key} {column}: {verdict} (committed={committed} all={over_all!r} success={over_success or 'n/a'})")
    return verdict == "NEITHER"


def compare_with_committed(rows: list[Row]) -> int:
    """Report every difference against the committed CSV. Returns the mismatch count.

    The committed file has no model or eps column, so only defended rows at a blank or
    training-budget epsilon have a counterpart. A key collision among those is a bug
    rather than a tie to break by ordering.
    """
    with ANALYSIS_CSV.open(newline="", encoding="utf-8") as handle:
        existing = list(csv.DictReader(handle))

    comparable: dict[tuple[str, str, str], Row] = {}
    for row in rows:
        if row.model != "pgd_at" or row.eps not in ("", _fmt(TRAIN_EPS)):
            continue
        key = (row.scope, row.attack, row.restarts)
        if key in comparable:
            raise ValueError(f"ambiguous comparison key {key}; the committed schema cannot distinguish these rows")
        comparable[key] = row

    mismatches = 0
    seen: set[tuple[str, str, str]] = set()

    for old in existing:
        key = (old["scope"], old["attack"], old["restarts"])
        if key in seen:
            print(f"DUPLICATE in committed CSV: {key}")
            continue
        seen.add(key)

        new = comparable.get(key)
        if new is None:
            print(f"DROPPED (no cache backs it): {key}")
            mismatches += 1
            continue

        for column, value in (
            ("accuracy", new.accuracy),
            ("ci_low", new.ci_low),
            ("ci_high", new.ci_high),
            ("success_rate", new.success_rate),
        ):
            old_text, new_text = old[column], str(value)
            if not old_text and not new_text:
                continue
            if not old_text or not new_text:
                print(f"{key} {column}: committed={old_text!r} recomputed={new_text!r}")
                mismatches += 1
                continue
            delta = abs(float(old_text) - float(new_text))
            if delta > COMPARE_TOLERANCE:
                print(f"{key} {column}: committed={old_text} recomputed={new_text} delta={delta:.3e}")
                mismatches += 1

        for column, over_all, over_success in (
            ("mean_linf", new.mean_linf_all, new.mean_linf_success),
            ("mean_l2", new.mean_l2_all, new.mean_l2_success),
        ):
            if not old[column] or float(old[column]) == 0.0:
                continue
            if _report_norm_convention(key, column, float(old[column]), over_all, over_success):
                mismatches += 1

    for key in comparable:
        if key not in seen:
            print(f"NEW: {key}")

    not_comparable = len(rows) - len(comparable)
    if not_comparable:
        print(f"note: {not_comparable} recomputed rows have no counterpart in the committed schema")

    return mismatches


def write_csv(path: Path, rows: list[dict[str, object]], header: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="overwrite the committed CSVs")
    args = parser.parse_args()

    if not CACHE_DIR.is_dir():
        raise FileNotFoundError(f"cache directory not found: {CACHE_DIR}; this module must live in experiments/")

    metadata = read_metadata()
    rows, subset_clean, pgd20_x10 = build_rows(metadata)
    distribution = build_class_distribution(pgd20_x10, subset_clean)

    mismatches = compare_with_committed(rows)
    unused = report_unused_caches()
    print(f"\n{len(rows)} rows recomputed, {mismatches} mismatches, {unused} unused cache files")

    if not args.write:
        print("dry run, nothing written; pass --write to overwrite")
        return

    write_csv(ANALYSIS_CSV, [asdict(row) for row in rows], tuple(f.name for f in fields(Row)))
    write_csv(CLASS_DIST_CSV, distribution, ("class_index", "class_name", "count", "share"))
    print(f"wrote {ANALYSIS_CSV}\nwrote {CLASS_DIST_CSV}")


if __name__ == "__main__":
    main()