from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd
from wildlife_datasets.datasets import WildlifeDataset

from animal_re_id.models import Calibration, EncounterPredictions, merge_data


@dataclass
class Similarities:
    priority: np.ndarray
    matcher: np.ndarray
    query: WildlifeDataset
    database: WildlifeDataset


class Method(ABC):
    # Selects which similarity is used, the calibration merges the matching parts
    def __init__(self, name: str, calibration: Calibration) -> None:
        self.name = name
        self.calibration = calibration

    def get_Bs(self, Bs: list[int]) -> list[int]:
        return list(Bs)

    def get_B_merged(self, matching_part: str, B: int | None) -> int | None:
        # Budget which the merged prediction spends on matching_part
        return B

    @abstractmethod
    def get_similarity(self, similarity: Similarities, B: int | None, B_max: int | None) -> np.ndarray:
        raise NotImplementedError


class PriorityMethod(Method):
    def get_Bs(self, Bs: list[int]) -> list[int]:
        # The priority does not use the matcher, so it is computed only for B=0
        return [0]

    def get_similarity(self, similarity: Similarities, B: int | None, B_max: int | None) -> np.ndarray:
        return similarity.priority


class MatcherMethod(Method):
    # The matcher restricted to the top B priority pairs of every query image
    def get_similarity(self, similarity: Similarities, B: int | None, B_max: int | None) -> np.ndarray:
        if B >= B_max:
            return similarity.matcher
        return restrict_similarity_by_B(similarity.priority, similarity.matcher, B)


class BudgetMethod(Method):
    # B is the number of matcher evaluations per query encounter, not per query image.
    # Single parts spend the whole B on their own pairs, merged splits B among the parts by shares.
    def __init__(self, name: str, calibration: Calibration, shares: dict[str, float]) -> None:
        super().__init__(name, calibration)
        self.shares = shares

    def get_B_merged(self, matching_part: str, B: int | None) -> int | None:
        # The part with the largest share gets what is left after rounding
        matching_part_main = max(self.shares, key=self.shares.get)
        if matching_part != matching_part_main:
            return round(self.shares[matching_part] * B)
        B_others = sum(round(share * B) for other, share in self.shares.items() if other != matching_part_main)
        return B - B_others

    def get_similarity(self, similarity: Similarities, B: int | None, B_max: int | None) -> np.ndarray:
        encounters = similarity.query.metadata["encounter_id"].to_numpy()
        return restrict_similarity_per_encounter(similarity.priority, similarity.matcher, encounters, B)


def restrict_similarity_by_B(similarity_priority: np.ndarray, similarity_matcher: np.ndarray, B: int) -> np.ndarray:
    n_rows, n_cols = similarity_priority.shape
    B = min(B, n_cols)
    top_idx = np.argpartition(-similarity_priority, B - 1, axis=1)[:, :B]

    mask = np.ones_like(similarity_matcher, dtype=bool)
    rows = np.arange(n_rows)[:, None]
    mask[rows, top_idx] = False

    similarity = similarity_matcher.copy()
    similarity[mask] = -np.inf
    return similarity


def restrict_similarity_per_encounter(similarity_priority: np.ndarray, similarity_matcher: np.ndarray, encounters: np.ndarray, B: int) -> np.ndarray:
    # Keep the matcher score only for the B pairs of every query encounter with the highest priority.
    # Rows are query images, encounters[i] is the encounter of query image i.
    similarity = np.full_like(similarity_matcher, -np.inf)
    rows_by_encounter = pd.Series(encounters).groupby(encounters).indices
    for rows in rows_by_encounter.values():
        # The matcher was computed only for some pairs, only these can be selected
        row, column = np.nonzero(np.isfinite(similarity_matcher[rows]))
        scores = similarity_priority[rows[row], column]
        best = np.argsort(-scores, kind="stable")[:B]
        rows_best = rows[row[best]]
        columns_best = column[best]
        similarity[rows_best, columns_best] = similarity_matcher[rows_best, columns_best]
    return similarity


def get_predictions(
    similarities: dict[str, Similarities],
    method: Method,
    k_max: int,
    B: int | None = None,
    B_max: int | None = None,
) -> dict[str, EncounterPredictions]:
    predictions = {}
    predictions_merged = []
    for matching_part, similarity in similarities.items():
        similarity_used = method.get_similarity(similarity, B, B_max)
        prediction = EncounterPredictions.classify(similarity_used, similarity.query, similarity.database, matching_part, method.name, k_max)
        predictions[matching_part] = prediction

        # Merged may spend a different budget on every part
        B_merged = method.get_B_merged(matching_part, B)
        if B_merged != B:
            similarity_used = method.get_similarity(similarity, B_merged, B_max)
            prediction = EncounterPredictions.classify(similarity_used, similarity.query, similarity.database, matching_part, method.name, k_max)
        predictions_merged.append(prediction)
    predictions["merged"] = merge_data(predictions_merged, method.calibration)
    return predictions
