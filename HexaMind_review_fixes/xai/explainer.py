"""Explainable AI module (FR-UI-02): SHAP and LIME explanations of a RUL prediction.

Both methods return the Stage 4 explanation shape used by
GET /predictions/{prediction_id}/explanation?method=shap|lime&top_k=3:

    {"method", "explained_model", "base_value", "model_output",
     "contributions": [{"feature", "contribution", "value"}, ...]   # sorted by |contribution|
     "all_contributions": [...]}                                      # every feature

`base_value + sum(all contributions) == model_output` holds for both methods, so the UI
can draw the same bar and waterfall charts whatever the method.

* Integrated Gradients (IG, Sundararajan et al. 2017) on the GRU: explains the SAME model that
  produces the RUL shown to the user. Gradients are taken with dropout off; attributions are
  summed over the 30 time steps so every feature gets one contribution.
* SHAP: exact TreeSHAP on the XGBoost baseline (a surrogate view; labelled as such).
* LIME (comparison): a local linear surrogate in the style of Ribeiro et al. (2016).
  Samples are drawn around the instance in standardised feature space, weighted by an
  exponential kernel, and fitted with weighted ridge regression. With z = (x - mean) / std of
  the training features, the surrogate is f(z) = b + sum_i w_i z_i, so base_value = b (the
  surrogate at an average engine) and contribution_i = w_i * z_i. `fidelity_r2` reports how
  well the surrogate fits the model locally.

The module has no Streamlit or FastAPI dependency: the backend XAI service can import it.
"""
from __future__ import annotations

import numpy as np

SHAP_LABEL = "XGBoost baseline (TreeSHAP)"
LIME_LABEL = "XGBoost baseline (LIME local surrogate)"
IG_LABEL = "GRU production model (Integrated Gradients)"
METHODS = ("ig", "shap", "lime")


def _package(method: str, label: str, features: list[str], x: np.ndarray, values: np.ndarray,
             base: float, top_k: int | None, extra: dict | None = None) -> dict:
    contributions = sorted(
        ({"feature": f, "contribution": round(float(v), 4), "value": round(float(x[i]), 4)}
         for i, (f, v) in enumerate(zip(features, values))),
        key=lambda c: abs(c["contribution"]), reverse=True)
    out = {
        "method": method,
        "explained_model": label,
        "base_value": round(float(base), 3),
        "model_output": round(float(base) + float(np.sum(values)), 3),
        "contributions": contributions if not top_k else contributions[: max(int(top_k), 1)],
        "all_contributions": contributions,
    }
    out.update(extra or {})
    return out


class RULExplainer:
    """SHAP / LIME for a tree model that predicts RUL from the 62 engineered features.

    Parameters
    ----------
    model : fitted XGBoost regressor (anything with `.predict(X)`)
    feature_names : model input order (artifacts/feature_order.json)
    background : training feature matrix (n, 62) used for the LIME statistics
    """

    def __init__(self, model, feature_names: list[str], background: np.ndarray,
                 lime_samples: int = 2000, random_state: int = 42):
        self.model = model
        self.features = list(feature_names)
        bg = np.asarray(background, dtype="float32")
        self.mean = bg.mean(axis=0)
        std = bg.std(axis=0)
        self.std = np.where(std > 1e-9, std, 1.0)
        self.lime_samples = int(lime_samples)
        self.random_state = int(random_state)
        self._tree = None

    # ------------------------------------------------------------------ SHAP
    @property
    def tree_explainer(self):
        if self._tree is None:
            import shap
            self._tree = shap.TreeExplainer(self.model)
        return self._tree

    def shap(self, x: np.ndarray, top_k: int | None = 3) -> dict:
        x = np.asarray(x, dtype="float32").reshape(1, -1)
        values = np.asarray(self.tree_explainer.shap_values(x))[0]
        base = float(np.ravel(self.tree_explainer.expected_value)[0])
        return _package("shap", SHAP_LABEL, self.features, x[0], values, base, top_k)

    # ------------------------------------------------------------------ LIME
    def lime(self, x: np.ndarray, top_k: int | None = 3) -> dict:
        from sklearn.linear_model import Ridge

        x = np.asarray(x, dtype="float32").reshape(-1)
        d = x.size
        rng = np.random.default_rng(self.random_state)
        z_x = (x - self.mean) / self.std
        z = z_x + rng.standard_normal((self.lime_samples, d)).astype("float32")
        z[0] = z_x  # always include the instance itself
        y = self.model.predict((z * self.std + self.mean).astype("float32"))
        width = 0.75 * np.sqrt(d)  # LIME default kernel width
        dist = np.linalg.norm(z - z_x, axis=1)
        weights = np.sqrt(np.exp(-(dist ** 2) / width ** 2))
        surrogate = Ridge(alpha=1.0).fit(z, y, sample_weight=weights)
        values = surrogate.coef_ * z_x
        r2 = float(surrogate.score(z, y, sample_weight=weights))
        local_pred = float(surrogate.intercept_ + values.sum())
        model_pred = float(self.model.predict(x.reshape(1, -1))[0])
        return _package("lime", LIME_LABEL, self.features, x, values, float(surrogate.intercept_), top_k,
                        extra={"fidelity_r2": round(r2, 3), "model_prediction": round(model_pred, 3),
                               "surrogate_prediction": round(local_pred, 3)})

    def explain(self, x: np.ndarray, method: str = "shap", top_k: int | None = 3) -> dict:
        if method == "shap":
            return self.shap(x, top_k)
        if method == "lime":
            return self.lime(x, top_k)
        raise ValueError("method must be 'shap' or 'lime'")


class SequenceIGExplainer:
    """Integrated Gradients for the GRU / LSTM / 1D-CNN RUL model (input shape (30, 62)).

    attribution_f = sum over time steps of (x - x0) * mean_alpha dF/dx at x0 + alpha (x - x0)

    The baseline x0 is the average training input (each feature's training mean, repeated over
    the 30 steps), so `base_value` is the RUL of an "average engine", the same idea as the
    SHAP base value. By the completeness property base_value + sum(contributions) ~= model output;
    the remaining gap is reported as `completeness_gap`.
    """

    def __init__(self, sequence_model, feature_names: list[str], feature_means: np.ndarray,
                 seq_len: int = 30, steps: int = 64):
        self.model = sequence_model  # torch nn.Module returning (batch,) RUL
        self.features = list(feature_names)
        self.baseline = np.tile(np.asarray(feature_means, dtype="float32").reshape(1, -1), (seq_len, 1))
        self.steps = int(steps)

    def _forward(self, torch, batch):
        return torch.clamp(self.model(batch), 0.0, 125.0)

    def explain(self, sequence: np.ndarray, method: str = "ig", top_k: int | None = 3) -> dict:
        if method != "ig":
            raise ValueError("SequenceIGExplainer only supports method='ig'")
        import torch

        x = torch.tensor(np.asarray(sequence, dtype="float32")[None, ...])
        x0 = torch.tensor(self.baseline[None, ...])
        alphas = torch.linspace(0.0, 1.0, self.steps + 1)[1:].view(-1, 1, 1)
        was_training = self.model.training
        self.model.eval()
        try:
            path = (x0 + alphas * (x - x0)).requires_grad_(True)
            with torch.backends.cudnn.flags(enabled=False):
                out = self._forward(torch, path)
                grads = torch.autograd.grad(out.sum(), path)[0]
            with torch.no_grad():
                f_x = float(self._forward(torch, x)[0])
                f_0 = float(self._forward(torch, x0)[0])
        finally:
            self.model.train(was_training)
        attributions = ((x - x0)[0] * grads.mean(dim=0)).detach().numpy()   # (30, 62)
        values = attributions.sum(axis=0)
        gap = f_x - (f_0 + float(values.sum()))
        last_step = np.asarray(sequence, dtype="float32")[-1]
        return _package("ig", IG_LABEL, self.features, last_step, values, f_0, top_k,
                        extra={"model_prediction": round(f_x, 3), "completeness_gap": round(gap, 3),
                               "note": "GRU with dropout off; the displayed RUL is the MC-dropout mean, so it can differ slightly."})
