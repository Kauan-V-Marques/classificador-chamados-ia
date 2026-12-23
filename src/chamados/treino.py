"""End-to-end training: data -> CV comparison -> calibrated model -> evaluation -> artifacts.

Usage::

    chamados-treinar --n 4000 --seed 42 --out models --reports reports
    chamados-treinar --data data/meus_chamados.csv     # columns: texto, categoria, prioridade
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from . import __version__
from .avaliacao import compute_metrics, error_analysis, plot_confusion, plot_reliability
from .gerador import CATEGORIES, PRIORITIES, generate_dataset
from .modelos import CANDIDATES, build_pipeline, compare_models, fit_calibrated, top_features

TARGETS = {"categoria": CATEGORIES, "prioridade": PRIORITIES}


@dataclass
class TrainConfig:
    n: int = 4000
    seed: int = 42
    noise: float = 1.0
    test_size: float = 0.2
    folds: int = 5
    models: tuple[str, ...] = CANDIDATES
    data: Path | None = None
    out: Path = Path("models")
    reports: Path | None = Path("reports")


def train(cfg: TrainConfig) -> dict:
    """Run the full pipeline; returns the metrics dictionary (also saved to disk)."""
    df = pd.read_csv(cfg.data) if cfg.data else generate_dataset(cfg.n, cfg.seed, cfg.noise)
    df = df.dropna(subset=["texto", "categoria", "prioridade"])
    combo = df["categoria"] + "|" + df["prioridade"]
    # stratify on category x priority when every combination has enough rows, else on category
    strata = combo if combo.value_counts().min() >= 2 else df["categoria"]
    train_df, test_df = train_test_split(df, test_size=cfg.test_size, random_state=cfg.seed, stratify=strata)
    bundle: dict = {"version": __version__, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    report: dict = {
        "data": {
            "source": str(cfg.data) if cfg.data else f"synthetic (n={cfg.n}, seed={cfg.seed}, noise={cfg.noise})",
            "train": len(train_df),
            "test": len(test_df),
        },  # fmt: skip
        "targets": {},
    }
    comparisons = []
    for target in TARGETS:
        comp = compare_models(train_df.texto, train_df[target], cfg.models, cfg.folds, cfg.seed)
        comp.insert(0, "target", target)
        comparisons.append(comp)
        best = comp.loc[comp.model != "baseline", "model"].iloc[0]
        model = fit_calibrated(best, train_df.texto, train_df[target], cfg.seed, cv=cfg.folds)
        classes = list(model.classes_)
        proba = model.predict_proba(list(test_df.texto))
        metrics = compute_metrics(test_df[target], proba, classes)
        errs = error_analysis(test_df.texto, test_df[target], proba, classes)
        interp = top_features(build_pipeline(best, cfg.seed).fit(list(train_df.texto), list(train_df[target])))
        bundle[target] = model
        report["targets"][target] = {
            "best_model": best,
            "classes": classes,
            "test_metrics": {k: v for k, v in metrics.items() if k != "per_class"},
            "per_class": {c: metrics["per_class"][c] for c in classes},
            "error_analysis": {
                k: v for k, v in errs.items() if k not in ("errors", "top_confusions", "confident_errors")
            },
            "top_confusions": errs["top_confusions"].to_dict("records"),
            "top_features": interp,
        }
        if cfg.reports:
            cfg.reports.mkdir(parents=True, exist_ok=True)
            y_pred = [classes[i] for i in proba.argmax(axis=1)]
            order = [c for c in TARGETS[target] if c in classes] + [c for c in classes if c not in TARGETS[target]]
            plot_confusion(test_df[target], y_pred, order, cfg.reports / f"confusion_{target}.png",
                           f"{target} - {best} (test set)")  # fmt: skip
            plot_reliability(test_df[target], proba, classes, cfg.reports / f"reliability_{target}.png",
                             f"Calibration - {target}")  # fmt: skip
            errs["confident_errors"].to_csv(cfg.reports / f"errors_{target}.csv", index=False)

    bundle["meta"] = {"targets": {t: report["targets"][t]["best_model"] for t in TARGETS}, "data": report["data"]}
    cfg.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, cfg.out / "modelo.joblib")
    comparison = pd.concat(comparisons, ignore_index=True)
    report["cv_comparison"] = comparison.round(4).to_dict("records")
    if cfg.reports:
        comparison.round(4).to_csv(cfg.reports / "model_comparison.csv", index=False)
        (cfg.reports / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train the ticket category/priority classifiers.")
    p.add_argument("--n", type=int, default=4000, help="synthetic tickets to generate")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise", type=float, default=1.0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--data", type=Path, default=None, help="CSV with texto, categoria, prioridade")
    p.add_argument("--models", nargs="+", default=list(CANDIDATES), choices=CANDIDATES)
    p.add_argument("--out", type=Path, default=Path("models"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    a = p.parse_args(argv)
    cfg = TrainConfig(a.n, a.seed, a.noise, 0.2, a.folds, tuple(a.models), a.data, a.out, a.reports)
    rep = train(cfg)
    for target, r in rep["targets"].items():
        m = r["test_metrics"]
        print(
            f"{target:10} best={r['best_model']:13} acc={m['accuracy']:.3f} f1_macro={m['f1_macro']:.3f} "
            f"log_loss={m['log_loss']:.3f} ece={m['ece']:.3f}"
        )
    print(f"model saved to {cfg.out / 'modelo.joblib'}")


if __name__ == "__main__":  # pragma: no cover
    main()
