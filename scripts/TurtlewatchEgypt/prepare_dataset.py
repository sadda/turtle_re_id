import pandas as pd
from wildlife_datasets.datasets import (
    TurtlewatchEgypt_Master,
    TurtlewatchEgypt_New,
    utils,
)
from wildlife_datasets.detection import run_detection

from animal_re_id.config import load_paths, resolve_path
from animal_re_id.models import turtle_detector

delete_corrupted = False
local_path = "config/paths.json"
paths = load_paths("TurtlewatchEgypt", local_path=local_path)
file_name = resolve_path(paths["file_name_individuals"])
root_new = resolve_path(paths["root_new"])
roots = [f"{root_new}/{r}" for r in paths["roots_new"]]
root_master = resolve_path(paths["root_heads"])
model = turtle_detector()


def drop_duplicate_bboxes(segmentation: pd.DataFrame) -> pd.DataFrame:
    # Bounding boxes equal after rounding would generate non-unique image_ids, keep the most confident one
    cols = ["bbox_x", "bbox_y", "bbox_w", "bbox_h"]
    keys = segmentation[cols].round(2)
    keys["image_id"] = segmentation["image_id"]
    order = segmentation["score"].sort_values(ascending=False, kind="stable").index
    duplicated = keys.loc[order].duplicated()
    return segmentation.drop(duplicated[duplicated].index)


for root in roots:
    # Load dataset
    dataset = TurtlewatchEgypt_New(root, file_name=file_name)

    # Delete corrupted files
    if delete_corrupted:
        corrupted = utils.find_corrupted_images(root)
        utils.delete_corrupted_images(root, corrupted)

    # Extract segmentation
    segmentation = run_detection(dataset, model)
    segmentation = drop_duplicate_bboxes(segmentation)
    segmentation.to_csv(f"{root}/segmentation.csv", index=False)

# Do the same for master database of heads
dataset = TurtlewatchEgypt_Master(root_master, file_name=file_name)
segmentation = run_detection(dataset, model)
segmentation = drop_duplicate_bboxes(segmentation)
segmentation.to_csv(f"{root_master}/segmentation.csv", index=False)
