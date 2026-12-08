from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd
from wildlife_datasets.datasets import WildlifeDataset

from .calibration import Calibration, IdentityCalibration

DEF_VALUES = [-np.inf, "", "", "", -1, -1]


@dataclass
class IdentityScores:
    matching_part: str
    matcher: str
    encounters: np.ndarray
    identities: np.ndarray
    scores: np.ndarray
    database_iloc: np.ndarray
    query_iloc: np.ndarray


class EncounterPredictions:
    def __init__(
        self,
        query: WildlifeDataset,
        database: WildlifeDataset,
        scores: dict,
        predictions: dict,
        matching_parts: str | dict,
        matchers: str | dict,
        database_iloc: dict,
        query_iloc: dict,
        k_max: int,
        identity_scores: IdentityScores | None = None,
    ) -> None:
        self.query = query
        self.database = database
        self.identity_scores = identity_scores
        self.scores = scores
        self.predictions = predictions
        self.database_iloc = database_iloc
        self.query_iloc = query_iloc
        self.k_max = k_max

        self.matching_parts = self._resolve_tag(matching_parts)
        self.matchers = self._resolve_tag(matchers)
        self._extend_data(k_max)

    @classmethod
    def classify(
        cls,
        similarity: np.ndarray,
        query: WildlifeDataset,
        database: WildlifeDataset,
        matching_part: str,
        matcher: str,
        k_max: int | None = None,
        encounter_col: str = "encounter_id",
        identity_col: str = "identity",
    ) -> "EncounterPredictions":
        encounter_groups = query.metadata.groupby(encounter_col).indices
        encounters = np.array(list(encounter_groups.keys()))
        identities_database = database.metadata[identity_col].to_numpy()

        # Best similarity of every encounter to every database image, and the query image that produced it
        similarity_by_encounter, query_iloc_by_encounter = [], []
        for row_idx in encounter_groups.values():
            sub = similarity[row_idx]
            argmax = sub.argmax(axis=0)
            similarity_by_encounter.append(sub[argmax, np.arange(sub.shape[1])])
            query_iloc_by_encounter.append(row_idx[argmax])
        similarity_by_encounter = np.vstack(similarity_by_encounter)
        query_iloc_by_encounter = np.vstack(query_iloc_by_encounter)

        # Scores were ranked in float32 before, keep the same precision
        similarity_by_encounter = similarity_by_encounter.astype(np.float32).astype(np.float64)

        # Best database image of every identity
        identities, identity_index = np.unique(identities_database, return_inverse=True)
        columns_sorted = np.argsort(identity_index, kind="stable")
        columns_by_identity = np.split(columns_sorted, np.cumsum(np.bincount(identity_index))[:-1])
        rows = np.arange(len(encounters))
        scores = np.empty((len(encounters), len(identities)))
        database_iloc = np.empty((len(encounters), len(identities)), dtype=int)
        for i, columns in enumerate(columns_by_identity):
            best = columns[similarity_by_encounter[:, columns].argmax(axis=1)]
            scores[:, i] = similarity_by_encounter[rows, best]
            database_iloc[:, i] = best
        query_iloc = query_iloc_by_encounter[rows[:, None], database_iloc]

        identity_scores = IdentityScores(matching_part, matcher, encounters, identities, scores, database_iloc, query_iloc)
        if k_max is None:
            k_max = len(identities)
        top = _get_top_k_columns(scores, k_max)
        return cls(
            query,
            database,
            _take_top_k(scores, top, encounters, scores, -np.inf),
            _take_top_k(np.broadcast_to(identities, scores.shape), top, encounters, scores, ""),
            _take_top_k(np.full(scores.shape, matching_part), top, encounters, scores, ""),
            _take_top_k(np.full(scores.shape, matcher), top, encounters, scores, ""),
            _take_top_k(database_iloc, top, encounters, scores, -1),
            _take_top_k(query_iloc, top, encounters, scores, -1),
            k_max,
            identity_scores,
        )

    def _extend_data(self, k_max: int) -> None:
        data = [self.scores, self.predictions, self.matching_parts, self.matchers, self.database_iloc, self.query_iloc]
        for var, fill_value in zip(data, DEF_VALUES):
            for encounter, value in var.items():
                var[encounter] = array_extend(value, k_max, fill_value)

    def _resolve_tag(self, tag: str | dict) -> dict:
        if isinstance(tag, str):
            return {encounter: np.full(len(score), tag) for encounter, score in self.scores.items()}
        elif isinstance(tag, dict):
            return tag
        else:
            raise ValueError("tag must be str or dict")

    def compute_matches(self, k: int, identities: dict[str, str]) -> int:
        if k == 1:
            return np.sum([identities[encounter] == pred[0] for encounter, pred in self.predictions.items()])
        else:
            return np.sum([np.isin(identities[encounter], pred[:k]) for encounter, pred in self.predictions.items()])

    def compute_matches_by_part(self, k: int, identities: dict[str, str]) -> list[tuple]:
        if k == 1:
            results = []
            for encounter, pred in self.predictions.items():
                success = identities[encounter] == pred[0]
                score = self.scores[encounter][0]
                matching_part = self.matching_parts[encounter][0]
                results.append((success, score, matching_part))
        else:
            raise NotImplementedError("Not yet implemented")
        return results

    def get_top_predictions(self, true_identities: dict[str, str] | None = None) -> pd.DataFrame:
        encounters = sorted(self.predictions)
        results = pd.DataFrame(
            {
                "encounter": encounters,
                "prediction": [self.predictions[encounter][0] for encounter in encounters],
                "matching_part": [self.matching_parts[encounter][0] for encounter in encounters],
                "similarity_score": [self.scores[encounter][0] for encounter in encounters],
            }
        )
        if true_identities is not None:
            results.insert(1, "true_identity", [true_identities[encounter] for encounter in encounters])
            results["in_database"] = results["true_identity"].isin(set(self.database.metadata["identity"]))
            results["correct"] = results["true_identity"] == results["prediction"]
        return results

    def extract_highest_predictions(
        self,
        *,
        sort_by: str = "similarity",
        min_similarity: float = 0,
        max_per_identity: int | None = None,
        unlimited_unknown: bool = True,
        max_per_encounter: int | None = None,
        max_matches: int | None = None,
    ) -> pd.DataFrame:
        # Flatten scores/predictions/matching_parts/matchers/database_iloc/query_iloc (dict[encounter -> array])
        # into one row per (encounter, candidate identity).
        encounters, scores, identities2, matching_part, matcher, database_iloc, query_iloc = [], [], [], [], [], [], []
        for encounter in self.scores:
            n = len(self.scores[encounter])
            encounters.extend([encounter] * n)
            scores.extend(self.scores[encounter])
            identities2.extend(self.predictions[encounter])
            matching_part.extend(self.matching_parts[encounter])
            matcher.extend(self.matchers[encounter])
            database_iloc.extend(self.database_iloc[encounter])
            query_iloc.extend(self.query_iloc[encounter])

        results = pd.DataFrame(
            {
                "encounter1": encounters,
                "identity2": identities2,
                "matching_part": matching_part,
                "matcher": matcher,
                "similarity_orig": scores,
                "database_iloc": database_iloc,
                "query_iloc": query_iloc,
            }
        )

        # Normalize similarity per (matching_part, matcher) (matching the old gather_df convention).
        # Sorting/filtering/capping below all use this normalized value, exactly as the old code did.
        results["similarity"] = results.groupby(["matching_part", "matcher"])["similarity_orig"].transform(lambda s: s / s.max())

        results = results[results["similarity"] > min_similarity]
        results = results.sort_values([sort_by, "encounter1", "identity2"], ascending=[False, True, True], kind="stable").reset_index(drop=True)

        results["identity1"] = self.query.metadata["identity"].to_numpy()[results["query_iloc"]]
        results["encounter2"] = self.database.metadata["encounter_id"].to_numpy()[results["database_iloc"]]
        results["image_id1"] = self.query.metadata["image_id"].to_numpy()[results["query_iloc"]]
        results["image_id2"] = self.database.metadata["image_id"].to_numpy()[results["database_iloc"]]

        # Keep only one match between unique images (the two directions of a pair now collide)
        image_id_min = results[["image_id1", "image_id2"]].min(axis=1)
        image_id_max = results[["image_id1", "image_id2"]].max(axis=1)
        results["key"] = image_id_min + "_" + image_id_max
        results = results.drop_duplicates(subset=["key", "matching_part"]).reset_index(drop=True)

        # Keep only at most max_per_identity matches per a pair of identities (unordered)
        if max_per_identity is not None:
            identity_pair = results[["identity1", "identity2"]]
            identity_lo, identity_hi = identity_pair.min(axis=1), identity_pair.max(axis=1)
            idx_remove = []
            for (lo, hi), group in results.groupby([identity_lo, identity_hi], sort=False):
                if unlimited_unknown and "unknown" in (lo, hi):
                    continue
                idx_remove.extend(group.index[max_per_identity:])
            results = results.drop(index=idx_remove)

        # Keep only at most max_per_encounter matches per query encounter
        if max_per_encounter is not None:
            results = results.groupby("encounter1", sort=False).head(max_per_encounter)

        # Keep only at most max_matches matches overall
        if max_matches is not None:
            results = results.iloc[:max_matches]

        # When the query is compared with itself, order each pair so that encounter1 < encounter2
        if self.query.metadata.equals(self.database.metadata):
            swap = results["encounter1"] > results["encounter2"]
            for col1, col2 in [("encounter1", "encounter2"), ("identity1", "identity2"), ("image_id1", "image_id2")]:
                results.loc[swap, [col1, col2]] = results.loc[swap, [col2, col1]].to_numpy()

        columns = [
            "encounter1",
            "encounter2",
            "identity1",
            "identity2",
            "image_id1",
            "image_id2",
            "matching_part",
            "matcher",
            "similarity",
            "similarity_orig",
        ]
        return results[columns].reset_index(drop=True)


def array_extend(x: np.ndarray, n: int, fill_value: float | int | str) -> np.ndarray:
    n_missing = n - len(x)
    if n_missing > 0:
        return np.concatenate((x, np.full(n_missing, fill_value)))
    return x


def _merge_wildlife_datasets(datasets: list[WildlifeDataset]) -> WildlifeDataset:
    first = datasets[0]
    for dataset in datasets:
        if dataset.root != first.root or dataset.img_load != first.img_load:
            raise ValueError("All EncounterPredictions must share the same dataset root and img_load to be merged")

    merged = deepcopy(first)
    merged.df = pd.concat([dataset.metadata for dataset in datasets], ignore_index=True)
    return merged


def _get_top_k_columns(scores: np.ndarray, k_max: int) -> np.ndarray:
    return np.argsort(-scores, axis=1, kind="stable")[:, :k_max]


def _take_top_k(matrix: np.ndarray, top: np.ndarray, encounters: np.ndarray, scores: np.ndarray, fill_value: float | int | str) -> dict:
    # Identities with -inf score were never matched, they are not predictions
    values = np.take_along_axis(matrix, top, axis=1)
    matched = np.isfinite(np.take_along_axis(scores, top, axis=1))
    values = np.where(matched, values, fill_value)
    return dict(zip(encounters, values))


def _align(matrix: np.ndarray, identity_scores: IdentityScores, encounters: np.ndarray, identities: np.ndarray, fill_value: float) -> np.ndarray:
    aligned = np.full((len(encounters), len(identities)), fill_value, dtype=matrix.dtype)
    rows = np.searchsorted(encounters, identity_scores.encounters)
    columns = np.searchsorted(identities, identity_scores.identities)
    aligned[rows[:, None], columns[None, :]] = matrix
    return aligned


def _add_offset(iloc: np.ndarray, offset: int) -> np.ndarray:
    return np.where(iloc == -1, -1, iloc + offset)


def merge_data(data: list[EncounterPredictions], calibration: Calibration | None = None) -> EncounterPredictions:
    k_max = data[0].k_max
    for d in data:
        if d.k_max != k_max:
            raise ValueError(f"All EncounterPredictions must already be padded/truncated to k_max={k_max}, got {d.k_max}")
        if d.identity_scores is None:
            raise ValueError("Only EncounterPredictions created by classify can be merged")

    # Different matching_parts use disjoint row subsets of the underlying dataset (see
    # MatchingDataset.for_matching_part), so query/database - and the iloc positions recorded
    # against them - can legitimately differ between instances. When they do, combine them into
    # one dataset and shift each instance's ilocs into that combined dataset's index space.
    same_query = all(d.query.metadata.equals(data[0].query.metadata) for d in data)
    if same_query:
        merged_query = data[0].query
        query_offsets = [0] * len(data)
    else:
        merged_query = _merge_wildlife_datasets([d.query for d in data])
        query_offsets = np.cumsum([0] + [len(d.query.metadata) for d in data])[:-1]

    same_database = all(d.database.metadata.equals(data[0].database.metadata) for d in data)
    if same_database:
        merged_database = data[0].database
        database_offsets = [0] * len(data)
    else:
        merged_database = _merge_wildlife_datasets([d.database for d in data])
        database_offsets = np.cumsum([0] + [len(d.database.metadata) for d in data])[:-1]

    # The columns of the calibration are the matching parts of data in the same order
    matching_parts = np.array([d.identity_scores.matching_part for d in data])
    matchers = np.array([d.identity_scores.matcher for d in data])
    if calibration is None:
        calibration = IdentityCalibration(list(matching_parts))
    if list(matching_parts) != calibration.matching_parts:
        raise ValueError(f"Matching parts of data {list(matching_parts)} differ from the calibration {calibration.matching_parts}")

    # Stack the (encounter x identity) matrices of all parts into (encounter x identity x part)
    encounters = np.unique(np.concatenate([d.identity_scores.encounters for d in data]))
    identities = np.unique(np.concatenate([d.identity_scores.identities for d in data]))
    scores, database_iloc, query_iloc = [], [], []
    for d, database_offset, query_offset in zip(data, database_offsets, query_offsets):
        s = d.identity_scores
        scores.append(_align(s.scores, s, encounters, identities, -np.inf))
        database_iloc.append(_add_offset(_align(s.database_iloc, s, encounters, identities, -1), database_offset))
        query_iloc.append(_add_offset(_align(s.query_iloc, s, encounters, identities, -1), query_offset))
    scores = np.stack(scores, axis=-1)
    database_iloc = np.stack(database_iloc, axis=-1)
    query_iloc = np.stack(query_iloc, axis=-1)

    # Fuse the parts. Labels and ilocs are taken from the part with the highest calibrated score.
    n_encounters, n_identities, n_parts = scores.shape
    scores_flat = scores.reshape(-1, n_parts)
    fused = calibration.predict(scores_flat).reshape(n_encounters, n_identities)
    best_part = calibration.transform(scores_flat).argmax(axis=1).reshape(n_encounters, n_identities, 1)
    best_database_iloc = np.take_along_axis(database_iloc, best_part, axis=-1)[..., 0]
    best_query_iloc = np.take_along_axis(query_iloc, best_part, axis=-1)[..., 0]
    best_part = best_part[..., 0]

    top = _get_top_k_columns(fused, k_max)
    return EncounterPredictions(
        merged_query,
        merged_database,
        _take_top_k(fused, top, encounters, fused, -np.inf),
        _take_top_k(np.broadcast_to(identities, fused.shape), top, encounters, fused, ""),
        _take_top_k(matching_parts[best_part], top, encounters, fused, ""),
        _take_top_k(matchers[best_part], top, encounters, fused, ""),
        _take_top_k(best_database_iloc, top, encounters, fused, -1),
        _take_top_k(best_query_iloc, top, encounters, fused, -1),
        k_max,
    )
