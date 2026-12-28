import ast
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy
from typing import Any, Self

import pandas as pd
from wildlife_datasets import datasets as wd_datasets
from wildlife_datasets.detection import load_segmentation

from ..config import resolve_path
from .utils import check_image_ids

SCORE_THRESHOLD = 0.8
SCORE_MIN = 0.3
MAX_PER_ENCOUNTER = 10
MIN_PER_ENCOUNTER = 2

MatchingParts = dict[str, dict[str, list[str]]]


def combine_datasets(wildlife_datasets: Sequence[wd_datasets.WildlifeDataset], encounter_prefixes: Iterable | None = None, **kwargs: Any) -> wd_datasets.WildlifeDataset:
    if encounter_prefixes is None:
        encounter_prefixes = range(len(wildlife_datasets))
    metadatas = []
    for wildlife_dataset, encounter_prefix in zip(wildlife_datasets, encounter_prefixes):
        metadata = wildlife_dataset.metadata.copy()
        if wildlife_dataset.root is not None:
            metadata["path"] = wildlife_dataset.root + "/" + metadata["path"]
        if "encounter_id" in metadata.columns:
            mask = ~metadata["encounter_id"].isnull()
            new_encounter_id = metadata.loc[mask, "encounter_id"].apply(lambda x: f"{encounter_prefix}_{x}")
            metadata.loc[mask, "encounter_id"] = new_encounter_id
        metadatas.append(metadata)
    metadatas = pd.concat(metadatas)
    return wd_datasets.WildlifeDataset(root=None, df=metadatas, **kwargs)


def combine_datasets_twe(
    master_root: str,
    roots: Sequence[str],
    file_name: str,
    load_segmentation: bool = True,
    encounter_prefixes: Iterable | None = None,
    **kwargs: Any,
) -> wd_datasets.TurtlewatchEgypt_New:

    dfs = []
    if encounter_prefixes is None:
        encounter_prefixes = range(len(roots))
    for root, encounter_prefix in zip(roots, encounter_prefixes):
        wildlife_dataset = wd_datasets.TurtlewatchEgypt_New(
            f"{master_root}/{root}",
            file_name=file_name,
            load_segmentation=load_segmentation,
        )
        wildlife_dataset.df["path"] = root.split("/")[-1] + "/" + wildlife_dataset.df["path"]
        wildlife_dataset.df["encounter_id"] = wildlife_dataset.df["encounter_id"].apply(lambda x: f"{encounter_prefix}_{x}")
        dfs.append(wildlife_dataset.df)
    df = pd.concat(dfs).reset_index(drop=True)
    return wd_datasets.TurtlewatchEgypt_New(root=master_root, df=df, **kwargs)


def combine_datasets_twe_from_paths(paths: dict, **kwargs: Any) -> wd_datasets.TurtlewatchEgypt_New:
    return combine_datasets_twe(
        resolve_path(paths["root_new"]),
        paths["roots_new"],
        resolve_path(paths["file_name_individuals"]),
        **kwargs,
    )


def combine_matching_parts(matching_parts1: MatchingParts, matching_parts2: MatchingParts) -> MatchingParts:
    assert matching_parts1.keys() == matching_parts2.keys()
    keys1 = matching_parts1.keys()
    keys2 = ["labels", "cols_unequal"]
    matching_parts = {key: {} for key in keys1}
    for key1 in keys1:
        for key2 in keys2:
            value1 = matching_parts1[key1][key2]
            value2 = matching_parts2[key1][key2]
            value = list(dict.fromkeys(value1 + value2))
            matching_parts[key1][key2] = value
    return matching_parts


def _in_intervals(x: Any, intervals: Iterable[tuple[Any, Any]]) -> bool:
    return any(lo <= x <= hi for lo, hi in intervals)


def _read_literal(file_name: str) -> Any:
    with open(file_name) as file:
        return ast.literal_eval(file.read())


class MatchingDataset(ABC):
    def __init__(self, wildlife_dataset: wd_datasets.WildlifeDataset, matching_parts: MatchingParts) -> None:
        self.wildlife_dataset = wildlife_dataset
        self.wildlife_dataset.metadata = self.wildlife_dataset.metadata.reset_index(drop=True)
        self.matching_parts = matching_parts

    @classmethod
    @abstractmethod
    def from_paths(cls, paths: dict, *args: Any, **kwargs: Any) -> Self:
        raise NotImplementedError

    def for_matching_part(self, matching_part: str) -> Self:
        labels = self.matching_parts[matching_part]["labels"]
        mask = self.wildlife_dataset.metadata["label"].isin(labels)
        wildlife_dataset = self.wildlife_dataset.get_subset(mask)

        narrowed = deepcopy(self)
        narrowed.wildlife_dataset = wildlife_dataset
        return narrowed


def _build_matching_parts(front_labels: list[str], hind_labels: list[str]) -> MatchingParts:
    return {
        "heads": {"labels": ["head"], "cols_unequal": []},
        "front flippers": {"labels": front_labels, "cols_unequal": ["label", "orientation"]},
        "hind flippers": {"labels": hind_labels, "cols_unequal": ["label", "orientation"]},
        "bodies": {"labels": ["turtle"], "cols_unequal": []},
    }


DETECTOR_PARTS = _build_matching_parts(["flipper_fl", "flipper_fr"], ["flipper_hl", "flipper_hr"])
MERGED_FLIPPER_PARTS = _build_matching_parts(["front flipper"], ["hind flipper"])


def _load_segmented(loader: Callable[..., wd_datasets.WildlifeDataset], *args: Any, dataset_kwargs: dict | None = None) -> wd_datasets.WildlifeDataset:
    kwargs = {"view": "bbox", **(dataset_kwargs or {}), "load_segmentation": True}
    return loader(*args, **kwargs)


def select_detections(
    wildlife_dataset: wd_datasets.WildlifeDataset,
    score_threshold: float = SCORE_THRESHOLD,
    score_min: float = SCORE_MIN,
    max_per_encounter: int = MAX_PER_ENCOUNTER,
    min_per_encounter: int = MIN_PER_ENCOUNTER,
) -> wd_datasets.WildlifeDataset:
    mask = []
    for _, df_label in wildlife_dataset.metadata.groupby("label"):
        for _, df_encounter in df_label.groupby("encounter_id"):
            df_encounter = df_encounter.sort_values("score", ascending=False)
            df_encounter = df_encounter.iloc[:max_per_encounter]
            df_encounter = df_encounter[df_encounter["score"] >= score_min]
            n_above = (df_encounter["score"] >= score_threshold).sum()
            if n_above >= min_per_encounter:
                df_encounter = df_encounter.iloc[:n_above]
            else:
                df_encounter = df_encounter.iloc[:min_per_encounter]
            mask.extend(df_encounter.index)
    return wildlife_dataset.get_subset(mask)


class TurtlesOfSMSRC(MatchingDataset):
    def __init__(self, root: str, dataset_kwargs: dict | None = None, subset_kwargs: dict | None = None) -> None:
        dataset_kwargs = dict(dataset_kwargs or {})
        rescue_centers = dataset_kwargs.pop("rescue_centers", None)

        wildlife_dataset = _load_segmented(wd_datasets.TurtlesOfSMSRC, root, dataset_kwargs=dataset_kwargs)
        if rescue_centers is not None:
            metadata = wildlife_dataset.metadata
            metadata["environment"] = metadata["encounter_id"].apply(lambda x: "abovewater" if _in_intervals(x, rescue_centers) else "underwater")
        super().__init__(select_detections(wildlife_dataset, **(subset_kwargs or {})), DETECTOR_PARTS)

    @classmethod
    def from_paths(cls, paths: dict, dataset_kwargs: dict | None = None, subset_kwargs: dict | None = None) -> Self:
        dataset_kwargs = dict(dataset_kwargs or {})
        if "file_name_replace_identity" in paths and "replace_identity" not in dataset_kwargs:
            dataset_kwargs["replace_identity"] = _read_literal(resolve_path(paths["file_name_replace_identity"]))
        if "file_name_rescue_centers" in paths and "rescue_centers" not in dataset_kwargs:
            file_name = resolve_path(paths["file_name_rescue_centers"])
            if os.path.exists(file_name):
                dataset_kwargs["rescue_centers"] = _read_literal(file_name)
        return cls(resolve_path(paths["root"]), dataset_kwargs=dataset_kwargs, subset_kwargs=subset_kwargs)


class Dataset_TurtleDetector(wd_datasets.Dataset_Metadata):
    def __init__(self, *args: Any, load_segmentation: bool = False, **kwargs: Any) -> None:
        self.load_segmentation = load_segmentation
        super().__init__(*args, **kwargs)

    def modify_metadata(self, metadata: pd.DataFrame) -> pd.DataFrame:
        check_image_ids(metadata)
        if "encounter_id" not in metadata.columns:
            metadata["encounter_id"] = metadata["image_id"]
        if self.load_segmentation:
            metadata = load_segmentation(metadata, os.path.join(self.get_root(), "segmentation.csv"))
        return metadata


class TurtlesFromMetadata(MatchingDataset):
    def __init__(self, root: str, dataset_kwargs: dict | None = None, subset_kwargs: dict | None = None) -> None:
        wildlife_dataset = _load_segmented(Dataset_TurtleDetector, root, dataset_kwargs=dataset_kwargs)
        super().__init__(select_detections(wildlife_dataset, **(subset_kwargs or {})), DETECTOR_PARTS)

    @classmethod
    def from_paths(cls, paths: dict, dataset_kwargs: dict | None = None, subset_kwargs: dict | None = None) -> Self:
        return cls(resolve_path(paths["root"]), dataset_kwargs=dataset_kwargs, subset_kwargs=subset_kwargs)


class TurtlewatchEgypt_Citizen(MatchingDataset):
    def __init__(self, root: str, dataset_kwargs: dict | None = None, subset_kwargs: dict | None = None) -> None:
        wildlife_dataset = _load_segmented(wd_datasets.TurtlewatchEgypt_Citizen, root, dataset_kwargs=dataset_kwargs)
        super().__init__(select_detections(wildlife_dataset, **(subset_kwargs or {})), DETECTOR_PARTS)

    @classmethod
    def from_paths(cls, paths: dict, dataset_kwargs: dict | None = None, subset_kwargs: dict | None = None) -> Self:
        return cls(resolve_path(paths["root_citizen"]), dataset_kwargs=dataset_kwargs, subset_kwargs=subset_kwargs)


class TurtlewatchEgypt_New(MatchingDataset):
    def __init__(
        self,
        root_master: str,
        roots: Sequence[str],
        file_name: str,
        dataset_kwargs: dict | None = None,
        subset_kwargs: dict | None = None,
    ) -> None:
        wildlife_dataset = _load_segmented(combine_datasets_twe, root_master, roots, file_name, dataset_kwargs=dataset_kwargs)
        wildlife_dataset.metadata["year"] = wildlife_dataset.metadata["path"].str[:4].astype(int)
        super().__init__(select_detections(wildlife_dataset, **(subset_kwargs or {})), DETECTOR_PARTS)

    @classmethod
    def from_paths(cls, paths: dict, dataset_kwargs: dict | None = None, subset_kwargs: dict | None = None) -> Self:
        return cls(
            resolve_path(paths["root_new"]),
            paths["roots_new"],
            resolve_path(paths["file_name_individuals"]),
            dataset_kwargs=dataset_kwargs,
            subset_kwargs=subset_kwargs,
        )


class SeaTurtleID2022(MatchingDataset):
    def __init__(self, root: str, dataset_kwargs: dict | None = None) -> None:
        dataset_kwargs = dict(dataset_kwargs or {})
        view = dataset_kwargs.pop("view", "bbox")

        metadata_h = wd_datasets.SeaTurtleID2022(root, category_name="head").metadata
        metadata_f = wd_datasets.SeaTurtleID2022(root, category_name="flipper").metadata
        metadata_t = wd_datasets.SeaTurtleID2022(root, category_name="turtle").metadata

        metadata_h["image_id"] = "h_" + metadata_h["image_id"].astype(str)
        metadata_h["label"] = "head"
        metadata_f["image_id"] = "f_" + metadata_f["image_id"].astype(str)
        metadata_t["image_id"] = "t_" + metadata_t["image_id"].astype(str)
        metadata_t["label"] = "turtle"

        mask = metadata_f["orientation"].astype(str).str.startswith("front")
        metadata_f.loc[mask, "label"] = "front flipper"
        mask = metadata_f["orientation"].astype(str).str.startswith("rear")
        metadata_f.loc[mask, "label"] = "hind flipper"

        metadata = pd.concat((metadata_h, metadata_f, metadata_t))
        dates = pd.to_datetime(metadata["date"])
        metadata["year"] = dates.apply(lambda x: x.year)
        metadata["encounter_id"] = metadata["identity"] + "_" + metadata["date"]

        wildlife_dataset = wd_datasets.SeaTurtleID2022(root, df=metadata, view=view)
        super().__init__(wildlife_dataset, MERGED_FLIPPER_PARTS)

    @classmethod
    def from_paths(cls, paths: dict, dataset_kwargs: dict | None = None) -> Self:
        return cls(resolve_path(paths["root"]), dataset_kwargs=dataset_kwargs)


class TurtlewatchEgypt_Master(MatchingDataset):
    def __init__(
        self,
        root_heads: str,
        root_flippers_front: str,
        root_flippers_hind: str,
        file_name: str,
        dataset_kwargs: dict | None = None,
        score_min: float = SCORE_MIN,
    ) -> None:
        dataset_kwargs = dict(dataset_kwargs or {})
        view = dataset_kwargs.pop("view", None)

        metadata_h = wd_datasets.TurtlewatchEgypt_Master(root_heads, file_name=file_name, load_segmentation=True, **dataset_kwargs).metadata
        metadata_f = wd_datasets.TurtlewatchEgypt_Master(root_flippers_front, file_name=file_name, **dataset_kwargs).metadata
        metadata_r = wd_datasets.TurtlewatchEgypt_Master(root_flippers_hind, file_name=file_name, **dataset_kwargs).metadata

        convertion = {
            "flipper_fr": "front flipper",
            "flipper_fl": "front flipper",
            "flipper_hl": "hind flipper",
            "flipper_hr": "hind flipper",
        }
        metadata_h["label"] = metadata_h["label"].replace(convertion)
        metadata_h["path"] = metadata_h["path"].apply(lambda x: os.path.join(root_heads, x))
        metadata_h = metadata_h[~metadata_h["label"].isnull()]
        metadata_h = metadata_h[metadata_h["score"] >= score_min]
        metadata_f["label"] = "front flipper"
        metadata_f["path"] = metadata_f["path"].apply(lambda x: os.path.join(root_flippers_front, x))
        metadata_r["label"] = "hind flipper"
        metadata_r["path"] = metadata_r["path"].apply(lambda x: os.path.join(root_flippers_hind, x))

        metadata = pd.concat((metadata_h, metadata_f, metadata_r))
        wildlife_dataset = wd_datasets.TurtlewatchEgypt_Master(
            root=None,
            df=metadata,
            view=view,
            file_name=file_name,
            **dataset_kwargs,
        )
        super().__init__(wildlife_dataset, MERGED_FLIPPER_PARTS)

    @classmethod
    def from_paths(cls, paths: dict, dataset_kwargs: dict | None = None, score_min: float = SCORE_MIN) -> Self:
        return cls(
            resolve_path(paths["root_heads"]),
            resolve_path(paths["root_flippers_front"]),
            resolve_path(paths["root_flippers_hind"]),
            resolve_path(paths["file_name_individuals"]),
            dataset_kwargs=dataset_kwargs,
            score_min=score_min,
        )


class TurtlewatchEgypt_Combined(MatchingDataset):
    def __init__(
        self,
        root_master: str,
        roots: Sequence[str],
        root_heads: str,
        root_flippers_front: str,
        root_flippers_hind: str,
        file_name: str,
        dataset_kwargs: dict | None = None,
        subset_kwargs: dict | None = None,
    ) -> None:
        dataset_kwargs = dict(dataset_kwargs or {})
        subset_kwargs = dict(subset_kwargs or {})

        score_min = subset_kwargs.pop("score_min", SCORE_MIN)

        matching_dataset1 = TurtlewatchEgypt_New(
            root_master,
            roots,
            file_name,
            dataset_kwargs=dataset_kwargs,
            subset_kwargs=subset_kwargs,
        )
        matching_dataset2 = TurtlewatchEgypt_Master(
            root_heads,
            root_flippers_front,
            root_flippers_hind,
            file_name,
            dataset_kwargs=dataset_kwargs,
            score_min=score_min,
        )
        wildlife_dataset = combine_datasets(
            [matching_dataset1.wildlife_dataset, matching_dataset2.wildlife_dataset],
            **dataset_kwargs,
        )
        matching_parts = combine_matching_parts(matching_dataset1.matching_parts, matching_dataset2.matching_parts)
        super().__init__(wildlife_dataset, matching_parts)

    @classmethod
    def from_paths(cls, paths: dict, dataset_kwargs: dict | None = None, subset_kwargs: dict | None = None) -> Self:
        return cls(
            resolve_path(paths["root_new"]),
            paths["roots_new"],
            resolve_path(paths["root_heads"]),
            resolve_path(paths["root_flippers_front"]),
            resolve_path(paths["root_flippers_hind"]),
            resolve_path(paths["file_name_individuals"]),
            dataset_kwargs=dataset_kwargs,
            subset_kwargs=subset_kwargs,
        )


class StripeSpotter(MatchingDataset):
    def __init__(self, root: str, dataset_kwargs: dict | None = None) -> None:
        matching_parts = {
            "bodies": {"labels": ["body"], "cols_unequal": []},
            "flanks": {"labels": ["flank"], "cols_unequal": []},
        }

        metadata_flanks = wd_datasets.StripeSpotter(root).metadata
        metadata_flanks["encounter_id"] = range(len(metadata_flanks))
        metadata_flanks["year"] = 2011
        metadata_flanks["label"] = "flank"
        metadata_bodies = metadata_flanks.copy()
        metadata_bodies["label"] = "body"
        metadata_bodies["bbox"] = None

        metadata = pd.concat((metadata_flanks, metadata_bodies))
        wildlife_dataset = wd_datasets.WildlifeDataset(root, df=metadata, view="bbox")

        super().__init__(wildlife_dataset, matching_parts)

    @classmethod
    def from_paths(cls, paths: dict, dataset_kwargs: dict | None = None) -> Self:
        return cls(resolve_path(paths["root"]), dataset_kwargs=dataset_kwargs)


class Melops(MatchingDataset):
    def __init__(self, root: str, dataset_kwargs: dict | None = None) -> None:
        matching_parts = {
            "heads": {"labels": ["head"], "cols_unequal": ["orientation"]},
            "headless": {"labels": ["headless"], "cols_unequal": ["orientation"]},
        }

        dataset_kwargs = dict(dataset_kwargs or {})
        view = dataset_kwargs.pop("view", "bbox")

        metadata_h = wd_datasets.Melops(root, bbox="head").metadata
        metadata_b = wd_datasets.Melops(root, bbox="headless").metadata

        metadata_h["image_id"] = "h_" + metadata_h["image_id"].astype(str)
        metadata_h["label"] = "head"
        metadata_b["image_id"] = "b_" + metadata_b["image_id"].astype(str)
        metadata_b["label"] = "headless"

        metadata = pd.concat((metadata_h, metadata_b))
        metadata["year"] = pd.to_datetime(metadata["date"]).dt.year
        metadata["encounter_id"] = metadata["identity"] + "_" + metadata["date"]

        wildlife_dataset = wd_datasets.WildlifeDataset(root, df=metadata, view=view)
        super().__init__(wildlife_dataset, matching_parts)

    @classmethod
    def from_paths(cls, paths: dict, dataset_kwargs: dict | None = None) -> Self:
        return cls(resolve_path(paths["root"]), dataset_kwargs=dataset_kwargs)
