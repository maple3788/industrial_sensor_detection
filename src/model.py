from dataclasses import dataclass
from typing import Sequence

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import IFOREST_CONTAMINATION, IFOREST_N_ESTIMATORS, RANDOM_SEED


@dataclass
class IsolationForestModel:
    model: Pipeline
    feature_cols: list[str]

    @classmethod
    def create_default(cls, feature_cols: Sequence[str]) -> "IsolationForestModel":
        pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "iforest",
                    IsolationForest(
                        n_estimators=IFOREST_N_ESTIMATORS,
                        contamination=IFOREST_CONTAMINATION,
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        return cls(model=pipe, feature_cols=list(feature_cols))

    def fit(self, df: pd.DataFrame) -> None:
        self.model.fit(df[self.feature_cols])

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Returns:
        - anomaly_score: larger is more anomalous
        - anomaly_flag_raw: 1 if predicted anomaly from IsolationForest.predict
        """
        out = df.copy()
        raw_score = self.model.decision_function(df[self.feature_cols])
        preds = self.model.predict(df[self.feature_cols])  # -1 anomaly, +1 normal
        out["anomaly_score"] = -raw_score
        out["anomaly_flag_raw"] = (preds == -1).astype(int)
        return out
