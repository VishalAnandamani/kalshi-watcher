"""Win-probability model for T20 chases (2nd innings only).

Loads the RETRAINED current-era logistic regression artifact produced by
train_model.py (trained on Cricsheet IPL 2023-2024 live states). The
pre-2023 model is NOT used anywhere in this package: it underprices
chasing teams by ~3x at entry levels (pre Impact Player rule) and is
unusable for live decisions. See 05d-kalshi-strategy-tuning.md.

Features (identical to backtest.py `features()`):
    balls_remaining/120, wickets_remaining/10, runs_required/100,
    required_run_rate/12, runs_scored/200, current_run_rate/12,
    runs_required_per_wicket/20
standardised with the artifact's mu/sd, then a logistic regression
(bias + 7 weights). Pure numpy — no sklearn needed.
"""
import json
import math
import os

DEFAULT_ARTIFACT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "model", "retrain_2023_2024.json")


def state_features(state):
    """Feature vector from a live chase state dict.

    state keys: balls_remaining, wickets_remaining, runs_required,
    runs_scored, balls_bowled.
    """
    br = state["balls_remaining"]
    wr = state["wickets_remaining"]
    rr = state["runs_required"]
    req_rr = (rr / br * 6.0) if br > 0 else 0.0
    curr_rr = (state["runs_scored"] / state["balls_bowled"] * 6.0) \
        if state["balls_bowled"] > 0 else 0.0
    return [br / 120.0, wr / 10.0, rr / 100.0, req_rr / 12.0,
            state["runs_scored"] / 200.0, curr_rr / 12.0,
            rr / max(wr, 1) / 20.0]


class ChaseModel:
    """Logistic-regression chase model loaded from a JSON artifact."""

    def __init__(self, artifact_path=DEFAULT_ARTIFACT):
        with open(artifact_path) as f:
            art = json.load(f)
        self.artifact_path = artifact_path
        self.trained_on = art.get("trained_on", "")
        self.validated_on = art.get("validated_on", "")
        self.weights = art["weights"]  # [bias, w1..w7]
        self.mu = art["mu"]
        self.sd = art["sd"]
        if len(self.weights) != 8 or len(self.mu) != 7 or len(self.sd) != 7:
            raise ValueError(f"bad artifact shape in {artifact_path}")

    def predict(self, state):
        """P(chasing team wins) for a live chase state dict."""
        x = state_features(state)
        z = self.weights[0]
        for wi, xi, mui, sdi in zip(self.weights[1:], x, self.mu, self.sd):
            z += wi * (xi - mui) / sdi
        z = max(-30.0, min(30.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def predict_many(self, states):
        return [self.predict(s) for s in states]
