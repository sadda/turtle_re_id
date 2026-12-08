from abc import ABC, abstractmethod

import numpy as np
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
