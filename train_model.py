#!/usr/bin/env python3
"""Retrain the calibrated IPL chase model and save it as a JSON artifact.

This is the model the Phase 1 watcher uses. It MUST be the retrained /
current-era model, NOT the original pre-2023 model: the old model
systematically underprices chasing teams by ~3x at entry levels (it was
trained before the 2023 Impact Player rule made chases easier) and is
unusable for live decisions. See 05d-kalshi-strategy-tuning.md,
"The miscalibration story".

Default training window: 2023-2024 live states (matches from the Cricsheet
IPL set), validated on 2025-2026. Before IPL 2027, re-run with
--train-years 2023 2024 2025 2026 to roll the window forward.

Usage:
    python3 train_model.py [--train-years 2023 2024] [--out model/retrain_2023_2024.json]

The artifact contains the logistic-regression weights, the feature
standardisation (mu/sd), the feature list, and validation calibration, so
the watcher can load it with no sklearn dependency (plain numpy).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BACKTEST_DIR = os.path.expanduser(
    "~/workspace/call-learning-notes/backtest")
sys.path.insert(0, BACKTEST_DIR)

from backtest import features, fit_logreg, predict_logreg  # noqa: E402
from tune_strategy import load_matches  # noqa: E402

FEATURES = [
    "balls_remaining/120",
    "wickets_remaining/10",
    "runs_required/100",
    "required_run_rate/12",
    "runs_scored/200",
    "current_run_rate/12",
    "runs_required_per_wicket/20",
]


def calibration_table(matches, probs_map):
    """Bucketed calibration over live (non-terminal) states."""
    preds, wins = [], []
    for m in matches:
        for s, p in zip(m["states"], probs_map[m["file"]]):
            if s["terminal"]:
                continue
            preds.append(float(p))
            wins.append(1.0 if m["chase_won"] else 0.0)
    preds, wins = np.array(preds), np.array(wins)
    out = []
    for lo in np.arange(0, 1.0, 0.1):
        mask = (preds >= lo) & (preds < lo + 0.1)
        if mask.sum():
            out.append({"bucket": round(float(lo), 1), "n": int(mask.sum()),
                        "mean_pred": round(float(preds[mask].mean()), 3),
                        "actual_win_rate": round(float(wins[mask].mean()), 3)})
    return out


def entry_state_calibration(matches, probs_map, thr, min_balls=60):
    """First-touch entry states: actual win rate vs mean predicted."""
    preds, wins = [], []
    for m in matches:
        for i, s in enumerate(m["states"]):
            if s["terminal"]:
                continue
            if s["balls_remaining"] >= min_balls and probs_map[m["file"]][i] <= thr:
                preds.append(float(probs_map[m["file"]][i]))
                wins.append(1.0 if m["chase_won"] else 0.0)
                break
    if not preds:
        return {"n": 0}
    return {"n": len(preds),
            "mean_pred_pct": round(100 * float(np.mean(preds)), 2),
            "actual_win_pct": round(100 * float(np.mean(wins)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-years", type=int, nargs="+", default=[2023, 2024],
                    help="Seasons to train on (default: 2023 2024)")
    ap.add_argument("--validate-years", type=int, nargs="+", default=[2025, 2026],
                    help="Seasons to validate on (default: 2025 2026)")
    ap.add_argument("--out", default=os.path.join(HERE, "model", "retrain_2023_2024.json"))
    args = ap.parse_args()

    _, test, _, _, _ = load_matches()
    train_matches = [m for m in test if m["year"] in args.train_years]
    val_matches = [m for m in test if m["year"] in args.validate_years]
    print(f"train years {args.train_years}: {len(train_matches)} matches; "
          f"validate years {args.validate_years}: {len(val_matches)} matches")

    Xtr, ytr = [], []
    for m in train_matches:
        for s in m["states"]:
            if s["terminal"]:
                continue
            Xtr.append(features(s))
            ytr.append(1.0 if m["chase_won"] else 0.0)
    Xtr, ytr = np.array(Xtr), np.array(ytr)
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    w = fit_logreg((Xtr - mu) / sd, ytr)
    print(f"trained on {len(Xtr)} live states; weights={np.round(w, 4).tolist()}")

    probs_map = {}
    for m in val_matches:
        X = np.array([features(s) for s in m["states"]])
        probs_map[m["file"]] = predict_logreg(w, (X - mu) / sd)

    calib = calibration_table(val_matches, probs_map)
    entry_calib = {f"thr{int(t * 100)}": entry_state_calibration(val_matches, probs_map, t)
                   for t in (0.05, 0.10, 0.15)}
    print("validation calibration:", calib)
    print("entry-state calibration:", entry_calib)

    artifact = {
        "model": "logistic_regression_ipl_chase",
        "trained_on": f"Cricsheet IPL, seasons {args.train_years}, "
                      f"{len(train_matches)} matches, {len(Xtr)} live states",
        "validated_on": f"seasons {args.validate_years}, {len(val_matches)} matches",
        "features": FEATURES,
        "weights": [round(float(x), 6) for x in w],  # [bias, w1..w7]
        "mu": [round(float(x), 6) for x in mu],
        "sd": [round(float(x), 6) for x in sd],
        "note": "RETRAINED current-era model. Do NOT replace with the "
                "pre-2023 model (trained <=2022) — it underprices chasers ~3x.",
        "validation_calibration": calib,
        "entry_state_calibration": entry_calib,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(artifact, f, indent=2)
    print(f"artifact written to {args.out}")


if __name__ == "__main__":
    main()
