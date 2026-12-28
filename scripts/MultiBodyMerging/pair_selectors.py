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

    def fit(self, pairs: pd.DataFrame) -> None:
        # pairs has columns matching_part, hit, priority and matcher, see get_calibration_pairs
        pass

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


class FittedSharesSelector(SharesSelector):
    # The calibration is fitted on (query encounter, database identity) scores selected with the same shares and B as for the queries
    def fit(self, pairs: pd.DataFrame) -> None:
        self.pairs = pairs.sort_values("priority", ascending=False, kind="stable")

    def fit_calibration(self, B: int) -> None:
        budgets = self.get_budgets(B)
        rank = self.pairs.groupby(["matching_part", "encounter_query"]).cumcount()
        budget = self.pairs["matching_part"].map(budgets).astype(float)
        pairs = self.pairs[rank < budget]

        matching_parts = self.calibration.matching_parts
        groups = pairs.groupby(["encounter_query", "identity_database"])
        hits = groups["hit"].first()
        scores = pairs.groupby(["encounter_query", "identity_database", "matching_part"])["matcher"].max()
        scores = scores.unstack("matching_part").reindex(index=hits.index, columns=matching_parts)
        self.calibration.fit(scores.fillna(-np.inf).to_numpy(dtype=float), hits.to_numpy(dtype=bool))

    def select(self, similarities: dict[str, Similarities], B: int) -> dict[str, np.ndarray]:
        self.fit_calibration(B)
        return super().select(similarities, B)


class PooledSelector(Selector):
    # The pairs of all matching parts compete for the budget, the pairs with the highest calibrated priority are selected
    def __init__(self, name: str, calibration: Calibration, calibration_priority: Calibration) -> None:
        super().__init__(name, calibration)
        self.calibration_priority = calibration_priority

    def fit(self, pairs: pd.DataFrame) -> None:
        matching_parts = self.calibration_priority.matching_parts
        scores = np.full((len(pairs), len(matching_parts)), -np.inf)
        for column, matching_part in enumerate(matching_parts):
            mask = (pairs["matching_part"] == matching_part).to_numpy()
            scores[mask, column] = pairs.loc[mask, "priority"].to_numpy()
        self.calibration_priority.fit(scores, pairs["hit"].to_numpy())

    def select(self, similarities: dict[str, Similarities], B: int) -> dict[str, np.ndarray]:
        # All pairs for which the matcher was computed, with their calibrated priority
        candidates = []
        for matching_part in self.calibration_priority.matching_parts:
            similarity = similarities[matching_part]
            rows, columns = np.nonzero(np.isfinite(similarity.matcher))
            scores = self.calibration_priority.transform_part(matching_part, similarity.priority[rows, columns])
            candidates_part = pd.DataFrame({
                "matching_part": matching_part,
                "encounter": similarity.query.metadata["encounter_id"].to_numpy()[rows],
                "row": rows,
                "column": columns,
                "score": scores,
            })
            candidates.append(candidates_part)
        candidates = pd.concat(candidates, ignore_index=True)

        # The B best pairs of every query encounter
        candidates = candidates.sort_values("score", ascending=False, kind="stable")
        best = candidates.groupby("encounter").head(B)

        selected = {}
        for matching_part in self.calibration_priority.matching_parts:
            similarity = similarities[matching_part]
            best_part = best[best["matching_part"] == matching_part]
            rows = best_part["row"].to_numpy()
            columns = best_part["column"].to_numpy()
            selected[matching_part] = np.full_like(similarity.matcher, -np.inf)
            selected[matching_part][rows, columns] = similarity.matcher[rows, columns]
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


def get_shortlist_pairs(similarities: dict[str, Similarities]) -> pd.DataFrame:
    # All pairs for which the matcher was computed
    pairs = []
    for matching_part, similarity in similarities.items():
        rows, columns = np.nonzero(np.isfinite(similarity.matcher))
        query = similarity.query.metadata.iloc[rows]
        database = similarity.database.metadata.iloc[columns]
        pairs_part = pd.DataFrame({
            "matching_part": matching_part,
            "image_id_query": query["image_id"].to_numpy(),
            "image_id_database": database["image_id"].to_numpy(),
            "encounter_query": query["encounter_id"].to_numpy(),
            "identity_database": database["identity"].to_numpy(),
            "hit": query["identity"].to_numpy() == database["identity"].to_numpy(),
            "priority": similarity.priority[rows, columns],
            "matcher": similarity.matcher[rows, columns],
        })
        pairs.append(pairs_part)
    return pd.concat(pairs, ignore_index=True)


def get_calibration_pairs(pairs_by_split: dict[str, pd.DataFrame], split_name: str, similarities: dict[str, Similarities]) -> pd.DataFrame:
    # Pairs of other splits whose both images are in the database of this split, so no query of this split is used.
    # For year splits, these are the pairs among the earlier years.
    pairs = []
    for split_name_other, pairs_other in pairs_by_split.items():
        if split_name_other == split_name:
            continue
        for matching_part, similarity in similarities.items():
            image_ids = similarity.database.metadata["image_id"]
            mask1 = pairs_other["matching_part"] == matching_part
            mask2 = pairs_other["image_id_query"].isin(image_ids)
            mask3 = pairs_other["image_id_database"].isin(image_ids)
            pairs.append(pairs_other[mask1 & mask2 & mask3])
    pairs = pd.concat(pairs, ignore_index=True)
    return pairs.drop_duplicates(["matching_part", "image_id_query", "image_id_database"])
