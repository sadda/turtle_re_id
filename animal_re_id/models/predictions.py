from copy import deepcopy

import numpy as np
import pandas as pd
from wildlife_datasets.datasets import WildlifeDataset
from wildlife_tools.inference import TopkClassifier

from .calibration import Calibration, IdentityCalibration

DEF_VALUES = [-np.inf, "", "", "", -1, -1]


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
    ) -> None:
        self.query = query
        self.database = database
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
        encounter_ids = list(encounter_groups.keys())
        identities_database = database.metadata[identity_col].to_numpy()

        similarity_by_encounter, query_iloc_by_encounter = [], []
        for row_idx in encounter_groups.values():
            sub = similarity[row_idx]
            argmax = sub.argmax(axis=0)
            similarity_by_encounter.append(sub[argmax, np.arange(sub.shape[1])])
            query_iloc_by_encounter.append(row_idx[argmax])
        similarity_by_encounter = np.vstack(similarity_by_encounter)
        query_iloc_by_encounter = np.vstack(query_iloc_by_encounter)

        if k_max is None:
            k_max = len(database)
        classifier = TopkClassifier(identities_database, k=k_max, return_all=True)
        predictions, scores, database_iloc = classifier(similarity_by_encounter)
        scores = scores.astype(np.float64)
        scores_dict = dict(zip(encounter_ids, scores))
        predictions_dict = dict(zip(encounter_ids, predictions))
        database_iloc_dict = dict(zip(encounter_ids, database_iloc))
        query_iloc_dict = {encounter_id: query_iloc_by_encounter[i][database_iloc[i]] for i, encounter_id in enumerate(encounter_ids)}
        return cls(query, database, scores_dict, predictions_dict, matching_part, matcher, database_iloc_dict, query_iloc_dict, k_max)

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


def _offset_iloc(iloc_dict: dict, offset: int) -> dict:
    if offset == 0:
        return iloc_dict
    return {encounter: np.where(value == -1, -1, value + offset) for encounter, value in iloc_dict.items()}


def _merge_wildlife_datasets(datasets: list[WildlifeDataset]) -> WildlifeDataset:
    first = datasets[0]
    for dataset in datasets:
        if dataset.root != first.root or dataset.img_load != first.img_load:
            raise ValueError("All EncounterPredictions must share the same dataset root and img_load to be merged")

    merged = deepcopy(first)
    merged.df = pd.concat([dataset.metadata for dataset in datasets], ignore_index=True)
    return merged


def _get_candidates(data: list[EncounterPredictions], database_offsets: list[int], query_offsets: list[int]) -> pd.DataFrame:
    candidates = []
    for d, database_offset, query_offset in zip(data, database_offsets, query_offsets):
        encounters = list(d.scores)
        candidates_d = pd.DataFrame(
            {
                "encounter": np.repeat(encounters, d.k_max),
                "identity": np.concatenate([d.predictions[encounter] for encounter in encounters]),
                "matching_part": np.concatenate([d.matching_parts[encounter] for encounter in encounters]),
                "matcher": np.concatenate([d.matchers[encounter] for encounter in encounters]),
                "score": np.concatenate([d.scores[encounter] for encounter in encounters]),
                "database_iloc": np.concatenate([d.database_iloc[encounter] for encounter in encounters]) + database_offset,
                "query_iloc": np.concatenate([d.query_iloc[encounter] for encounter in encounters]) + query_offset,
            }
        )
        candidates.append(candidates_d[np.isfinite(candidates_d["score"])])
    return pd.concat(candidates, ignore_index=True)


def merge_data(data: list[EncounterPredictions], calibration: Calibration | None = None) -> EncounterPredictions:
    k_max = data[0].k_max
    for d in data:
        if d.k_max != k_max:
            raise ValueError(f"All EncounterPredictions must already be padded/truncated to k_max={k_max}, got {d.k_max}")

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

    # One row per candidate of every matching part
    candidates = _get_candidates(data, database_offsets, query_offsets)
    if calibration is None:
        calibration = IdentityCalibration(list(pd.unique(candidates["matching_part"])))
    unknown_parts = set(candidates["matching_part"]) - set(calibration.matching_parts)
    if unknown_parts:
        raise ValueError(f"Matching parts {sorted(unknown_parts)} are not in the calibration {calibration.matching_parts}")

    # Keep the best candidate for each encounter, identity and matching part
    candidates = candidates.sort_values("score", ascending=False, kind="stable")
    candidates = candidates.drop_duplicates(["encounter", "identity", "matching_part"])

    # Score table with one row per (encounter, identity) and one column per matching part
    score_table = candidates.pivot(index=["encounter", "identity"], columns="matching_part", values="score")
    score_table = score_table.reindex(columns=calibration.matching_parts).fillna(-np.inf)
    scores = score_table.to_numpy()

    # Fuse the matching parts. Matcher and ilocs are taken from the part with the highest calibrated score.
    scores_calibrated = calibration.transform(scores)
    best_matching_part = np.array(calibration.matching_parts)[scores_calibrated.argmax(axis=1)]
    fused = pd.DataFrame({"score": calibration.predict(scores), "matching_part": best_matching_part}, index=score_table.index)
    fused = fused.reset_index()
    fused = fused.merge(candidates.drop(columns="score"), on=["encounter", "identity", "matching_part"])

    # Keep the k_max best identities for each encounter
    fused = fused.sort_values("score", ascending=False, kind="stable")
    fused = fused.groupby("encounter").head(k_max)

    # Split the rows by encounter: after a stable sort by encounter, each encounter is one contiguous block
    fused = fused.sort_values("encounter", kind="stable")
    encounters_fused, starts = np.unique(fused["encounter"].to_numpy(), return_index=True)
    block_by_encounter = dict(zip(encounters_fused, np.split(np.arange(len(fused)), starts[1:])))

    fields = ["scores", "predictions", "matching_parts", "matchers", "database_iloc", "query_iloc"]
    columns = ["score", "identity", "matching_part", "matcher", "database_iloc", "query_iloc"]
    merged = {field: {} for field in fields}
    encounters = set().union(*[d.scores for d in data])
    for field, column, fill_value in zip(fields, columns, DEF_VALUES):
        values_all = fused[column].to_numpy()
        for encounter in encounters:
            block = block_by_encounter.get(encounter, [])
            merged[field][encounter] = array_extend(values_all[block], k_max, fill_value)

    return EncounterPredictions(
        merged_query,
        merged_database,
        merged["scores"],
        merged["predictions"],
        merged["matching_parts"],
        merged["matchers"],
        merged["database_iloc"],
        merged["query_iloc"],
        k_max,
    )
