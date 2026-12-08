from abc import ABC, abstractmethod

import numpy as np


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


class IdentityCalibration(Calibration):
    def transform(self, scores: np.ndarray) -> np.ndarray:
        return scores
