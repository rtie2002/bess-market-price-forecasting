"""Four-market baselines, shared MLP and a rare-event price mixture."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class SeasonalMedian:
    def fit(self, x, y):
        self.by_slot = y.groupby([x["slot"], x["is_weekend"]]).median()
        return self

    def predict(self, x):
        return self.by_slot.loc[list(zip(x["slot"], x["is_weekend"]))].to_numpy()


def preprocessing():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())


@dataclass
class PointModel:
    kind: str
    seed: int

    def fit(self, x, y, valid=None):
        self.transform = preprocessing().fit(x)
        values = self.transform.transform(x)
        self.center = y.median().to_numpy()
        self.scale = (y.quantile(.75) - y.quantile(.25)).to_numpy().clip(min=1e-6)
        scaled = np.arcsinh((y.to_numpy() - self.center) / self.scale)
        self.curves = []
        if self.kind.startswith("mlp"):
            # A shared hidden representation has four distinct linear output
            # units. Independent MLPs use the same optimizer and feature inputs.
            outputs = [scaled] if self.kind == "mlp_shared" else list(scaled.T)
            self.models = [
                MLPRegressor(hidden_layer_sizes=(64, 32), alpha=.01, batch_size=128,
                             learning_rate_init=.001, random_state=self.seed + i)
                for i in range(len(outputs))
            ]
            if valid is not None:
                vx, vy = valid
                validation = self.transform.transform(vx)
                observed = np.arcsinh((vy.to_numpy() - self.center) / self.scale)
            for epoch in range(1, 81):
                for model, target in zip(self.models, outputs):
                    model.partial_fit(values, target)
                if valid is not None:
                    self.curves.append({
                        "epoch": epoch,
                        "train_mse": float(np.square(self.scaled_predict(values) - scaled).mean()),
                        "validation_mse": float(np.square(self.scaled_predict(validation) - observed).mean()),
                    })
        else:
            self.models = []
            for target in scaled.T:
                if self.kind == "ridge":
                    model = Ridge(alpha=10)
                else:
                    model = HistGradientBoostingRegressor(
                        learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=20,
                        max_iter=220, l2_regularization=1, early_stopping=False,
                        random_state=self.seed,
                    )
                self.models.append(model.fit(values, target))
        return self

    def scaled_predict(self, values):
        return np.column_stack([model.predict(values) for model in self.models])

    def predict(self, x):
        return self.center + self.scale * np.sinh(self.scaled_predict(self.transform.transform(x)))


class SpikeRisk:
    """Per-market logistic risk of exceeding that fold's train P99."""

    def fit(self, x, y):
        self.thresholds = y.quantile(.99).to_numpy()
        self.transform = preprocessing().fit(x)
        values = self.transform.transform(x)
        flags = y.to_numpy() > self.thresholds
        self.frequency = flags.mean(axis=0)
        self.models = [
            LogisticRegression(C=.5, max_iter=400).fit(values, event)
            if event.any() and (~event).any() else None for event in flags.T
        ]
        self.high_price = np.array([
            np.median(price[event]) if event.any() else threshold
            for price, event, threshold in zip(y.to_numpy().T, flags.T, self.thresholds)
        ])
        return self

    def predict(self, x):
        values = self.transform.transform(x)
        return np.column_stack([
            model.predict_proba(values)[:, 1] if model is not None else np.full(len(x), rate)
            for model, rate in zip(self.models, self.frequency)
        ])
