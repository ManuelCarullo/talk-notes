import json

import pytest
from conftest import CAMERA_BOX
from conftest import SLIDE_BOX as BOX

from talk_notes.crop import auto_crop
from talk_notes.llm import FakeLLM, LLMError


def _answer(box, camera=None):
    return json.dumps({"box": box, "camera": camera, "layout": "slide box with branding around it"})


def test_snaps_a_rough_model_box_to_the_slide_edges(video, tmp_path):
    # The model's box is a few percent off on every side.
    llm = FakeLLM([_answer([0.17, 0.08, 0.95, 0.78])])

    result = auto_crop(video, tmp_path, llm)

    w, h, x, y = map(int, result["crop"].split(":"))
    assert abs(x - BOX["x"]) <= 3 and abs(y - BOX["y"]) <= 3
    assert abs(w - BOX["w"]) <= 6 and abs(h - BOX["h"]) <= 6
    _prompt, files = llm.calls[0]
    assert len(files) == 8 and all(f.suffix == ".jpg" for f in files)
    assert result["layout"] == "slide box with branding around it"
    assert (tmp_path / "preview.jpg").exists()
    assert not list(tmp_path.glob("frame_*.jpg"))


def test_box_on_a_0_to_1000_grid_is_read_as_fractions(video, tmp_path):
    # Qwen-VL answers on its native grid; here the camera box too, next to a fractional slide box.
    llm = FakeLLM([_answer([170, 80, 950, 780], camera=[0, 0, 1.0, 1.0])])
    w, h, x, y = map(int, auto_crop(video, tmp_path, llm)["crop"].split(":"))
    assert abs(x - BOX["x"]) <= 3 and abs(y - BOX["y"]) <= 3
    assert abs(w - BOX["w"]) <= 6 and abs(h - BOX["h"]) <= 6


def test_null_box_means_full_frame(video, tmp_path):
    assert auto_crop(video, tmp_path, FakeLLM([_answer(None)]))["crop"] is None


@pytest.mark.parametrize("answer", [LLMError("claude not found"), "no json here", _answer([0.1, 0.1, 0.15, 0.9])])
def test_failures_return_none_and_clean_up(video, tmp_path, answer):
    assert auto_crop(video, tmp_path, FakeLLM([answer])) is None
    assert not list(tmp_path.glob("*.jpg"))


def test_overlaid_camera_becomes_a_mask_relative_to_the_slide_area(camera_video, tmp_path):
    # Rough camera box from the model, in whole-frame fractions.
    rough = [0.76, 0.54, 0.92, 0.78]
    result = auto_crop(camera_video, tmp_path, FakeLLM([_answer([0.17, 0.08, 0.95, 0.78], rough)]))

    left, top, right, bottom = result["mask"]
    # expected: the camera box in slide-area fractions, widened by the margin
    exp_left = (CAMERA_BOX["x"] - BOX["x"]) / BOX["w"]
    exp_right = (CAMERA_BOX["x"] + CAMERA_BOX["w"] - BOX["x"]) / BOX["w"]
    exp_top = (CAMERA_BOX["y"] - BOX["y"]) / BOX["h"]
    exp_bottom = (CAMERA_BOX["y"] + CAMERA_BOX["h"] - BOX["y"]) / BOX["h"]
    assert exp_left - 0.04 < left <= exp_left and exp_right <= right < exp_right + 0.04
    assert exp_top - 0.05 < top <= exp_top and exp_bottom <= bottom < exp_bottom + 0.05
    assert result["model_camera"] == rough


def test_bad_camera_box_drops_only_the_mask(video, tmp_path):
    result = auto_crop(video, tmp_path, FakeLLM([_answer([0.17, 0.08, 0.95, 0.78], [0.5, 0.5, 0.5, 0.5])]))
    assert result["crop"] is not None and result["mask"] is None
