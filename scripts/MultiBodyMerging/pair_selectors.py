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


class Selector(ABC):
    # Selects at most B pairs per query encounter for which the matcher is used, the calibration merges the matching parts
    def __init__(self, name: str, calibration: Calibration) -> None:
        self.name = name
        self.calibration = calibration

    @abstractmethod
    def select(self, similarities: dict[str, Similarities], B: int) -> dict[str, np.ndarray]:
        # Matcher similarity of the selected pairs for every used matching part, -inf for the other pairs
        raise NotImplementedError


class SharesSelector(Selector):
    # Every matching part gets a fixed share of B, the pairs with the highest priority are selected
    def __init__(self, name: str, calibration: Calibration, shares: dict[str, float]) -> None:
        super().__init__(name, calibration)
        self.shares = shares

    def get_budgets(self, B: int) -> dict[str, int]:
        # The part with the largest share gets what is left after rounding
        matching_part_main = max(self.shares, key=self.shares.get)
        budgets = {}
        for matching_part, share in self.shares.items():
            if matching_part != matching_part_main:
                budgets[matching_part] = round(share * B)
        budgets[matching_part_main] = B - sum(budgets.values())
        return budgets

    def select(self, similarities: dict[str, Similarities], B: int) -> dict[str, np.ndarray]:
        budgets = self.get_budgets(B)
        selected = {}
        for matching_part in self.shares:
            similarity = similarities[matching_part]
            encounters = similarity.query.metadata["encounter_id"].to_numpy()
            selected[matching_part] = restrict_similarity_per_encounter(similarity.priority, similarity.matcher, encounters, budgets[matching_part])
        return selected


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


def get_predictions(similarities: dict[str, Similarities], selector: Selector, k_max: int, B: int) -> EncounterPredictions:
    selected = selector.select(similarities, B)
    predictions = []
    for matching_part, similarity_selected in selected.items():
        similarity = similarities[matching_part]
        prediction = EncounterPredictions.classify(similarity_selected, similarity.query, similarity.database, matching_part, selector.name, k_max)
        predictions.append(prediction)
    return merge_data(predictions, selector.calibration)
