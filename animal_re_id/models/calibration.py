from abc import ABC, abstractmethod

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from wildlife_tools.similarity.calibration import IsotonicCalibration as IsotonicRegression


class Calibration(ABC):
    def __init__(self, matching_parts: list[str]) -> None:
        self.matching_parts = list(matching_parts)

    def fit(self, scores: np.ndarray, hits: np.ndarray) -> None:
        pass

    @abstractmethod
    def transform(self, scores: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return self.transform(scores).max(axis=1)

    def transform_part(self, matching_part: str, scores: np.ndarray) -> np.ndarray:
        # Transform scores of one matching part only
        column = self.matching_parts.index(matching_part)
        table = np.full((len(scores), len(self.matching_parts)), -np.inf)
        table[:, column] = scores
        return self.transform(table)[:, column]


class IdentityCalibration(Calibration):
    def transform(self, scores: np.ndarray) -> np.ndarray:
        return scores


class IsotonicCalibration(Calibration):
    # One isotonic regression per matching part, fitted on the scores in its column
    def __init__(self, matching_parts: list[str]) -> None:
        super().__init__(matching_parts)
        self.regressions = {}

    def fit(self, scores: np.ndarray, hits: np.ndarray) -> None:
        self.regressions = {}
        for column, matching_part in enumerate(self.matching_parts):
            mask = np.isfinite(scores[:, column])
            # Without both hits and non-hits for every part, the calibration stays unfitted
            if len(np.unique(hits[mask])) < 2:
                self.regressions = {}
                return
            regression = IsotonicRegression()
            regression.fit(scores[mask, column], hits[mask])
            self.regressions[matching_part] = regression

    def transform(self, scores: np.ndarray) -> np.ndarray:
        # An unfitted calibration does not change the scores
        if not self.regressions:
            return scores
        calibrated = np.full(scores.shape, -np.inf)
        for column, matching_part in enumerate(self.matching_parts):
            mask = np.isfinite(scores[:, column])
            probability = self.regressions[matching_part].predict(scores[mask, column])
            # Isotonic regression maps many scores to the same value, the raw score breaks these ties
            calibrated[mask, column] = probability + 1e-9 * scores[mask, column]
        return calibrated


class IsotonicMeanCalibration(IsotonicCalibration):
    # WildFusion: mean of the calibrated scores over the available matching parts
    def predict(self, scores: np.ndarray) -> np.ndarray:
        if not self.regressions:
            return super().predict(scores)
        calibrated = self.transform(scores)
        available = np.isfinite(calibrated)
        n_available = available.sum(axis=1)
        total = np.where(available, calibrated, 0).sum(axis=1)
        mean = total / np.maximum(n_available, 1)
        return np.where(n_available > 0, mean, -np.inf)


class LogisticCalibration(IdentityCalibration):
    # Algasov et al. (IJCV 2026): one logistic regression on the scores of all matching parts
    def __init__(self, matching_parts: list[str]) -> None:
        super().__init__(matching_parts)
        self.regression = None

    def _get_features(self, scores: np.ndarray) -> np.ndarray:
        # Missing scores are replaced by zero and marked by an indicator
        missing = ~np.isfinite(scores)
        filled = np.where(missing, 0, scores)
        return np.hstack([filled, missing])

    def fit(self, scores: np.ndarray, hits: np.ndarray) -> None:
        self.regression = None
        # Without both hits and non-hits, the calibration stays unfitted
        if len(np.unique(hits)) < 2:
            return
        regression = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        regression.fit(self._get_features(scores), hits)
        self.regression = regression

    def predict(self, scores: np.ndarray) -> np.ndarray:
        # An unfitted calibration uses the maximum over the matching parts
        if self.regression is None:
            return super().predict(scores)
        fused = np.full(len(scores), -np.inf)
        mask = np.isfinite(scores).any(axis=1)
        if not mask.any():
            return fused
        features = self._get_features(scores[mask])
        probability = self.regression.predict_proba(features)[:, 1]
        # The log-odds break ties between probabilities rounded to the same value
        fused[mask] = probability + 1e-9 * self.regression.decision_function(features)
        return fused
