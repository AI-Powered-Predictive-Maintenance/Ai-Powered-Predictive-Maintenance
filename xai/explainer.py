"""Explainable AI module (FR-UI-02): SHAP and LIME explanations of a RUL prediction.

Both methods return the Stage 4 explanation shape used by
GET /predictions/{prediction_id}/explanation?method=shap|lime&top_k=3:

    {"method", "explained_model", "base_value", "model_output",
     "contributions": [{"feature", "contribution", "value"}, ...]   # sorted by |contribution|
     "all_contributions": [...]}                                      # every feature

`base_value + sum(all contributions) == model_output` holds for both methods, so the UI
can draw the same bar and waterfall charts whatever the method.

* SHAP (primary, Stage 4 design decision): exact TreeSHAP on the XGBoost point model.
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
