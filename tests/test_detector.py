from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from wildlife_datasets.datasets import WildlifeDataset

import animal_re_id.models.detector as detector_module
from animal_re_id.models.detector import run_detection_cached, turtle_detector


class TestTurtleDetector:
    def test_downloads_model_and_loads_yolo(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_download = MagicMock(return_value="/cache/turtle_detector.pt")
        fake_yolo = MagicMock(return_value="yolo_model")
        monkeypatch.setattr(detector_module, "hf_hub_download", fake_download)
        monkeypatch.setattr(detector_module, "YOLO", fake_yolo)

        result = turtle_detector()

        fake_download.assert_called_once_with(repo_id="BVRA/TurtleDetector", filename="turtle_detector.pt")
        fake_yolo.assert_called_once_with("/cache/turtle_detector.pt")
        assert result == "yolo_model"

    def test_custom_repo_and_filename_are_forwarded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_download = MagicMock(return_value="/cache/custom.pt")
        fake_yolo = MagicMock(return_value="yolo_model")
        monkeypatch.setattr(detector_module, "hf_hub_download", fake_download)
        monkeypatch.setattr(detector_module, "YOLO", fake_yolo)

        turtle_detector(repo_id="Org/Model", filename="custom.pt")

        fake_download.assert_called_once_with(repo_id="Org/Model", filename="custom.pt")
        fake_yolo.assert_called_once_with("/cache/custom.pt")


class TestDetectionCacheWrites:
    def test_complete_cache_is_read_only(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        metadata = pd.DataFrame({"image_id": ["0000000001", "0000000002"], "path": ["one.jpg", "two.jpg"], "identity": ["unknown", "unknown"]})
        dataset = WildlifeDataset(root=str(tmp_path), df=metadata, check_files=False)
        cache = tmp_path / "segmentation.csv"
        cache.write_text("image_id,score\n0000000001,0.9\n0000000001,0.8\n0000000002,0.7\n")
        write = MagicMock()
        monkeypatch.setattr(pd.DataFrame, "to_csv", write)
        model = MagicMock()

        result = run_detection_cached(dataset, model, str(cache))

        assert result["score"].tolist() == [0.9, 0.8, 0.7]
        model.predict.assert_not_called()
        write.assert_not_called()

    def test_failed_update_preserves_previous_detections(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        metadata = pd.DataFrame({"image_id": ["0000000002"], "path": ["two.jpg"], "identity": ["unknown"]})
        dataset = WildlifeDataset(root=str(tmp_path), df=metadata, check_files=False)
        cache = tmp_path / "segmentation.csv"
        previous = "image_id,score\n0000000001,0.9\n0000000002,0.8\n"
        cache.write_text(previous)

        def fail_write(self: pd.DataFrame, path: Path, index: bool) -> None:
            Path(path).write_text("image_id,score\n")
            raise OSError("disk full")

        with monkeypatch.context() as patch:
            patch.setattr(pd.DataFrame, "to_csv", fail_write)
            with pytest.raises(OSError, match="disk full"):
                run_detection_cached(dataset, MagicMock(), str(cache))
        assert cache.read_text() == previous
        assert list(tmp_path.iterdir()) == [cache]

        run_detection_cached(dataset, MagicMock(), str(cache))
        assert pd.read_csv(cache, dtype={"image_id": str})["image_id"].tolist() == ["0000000002"]
