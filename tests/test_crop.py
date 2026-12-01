import json

import pytest

from talk_notes.crop import auto_crop
from talk_notes.llm import FakeLLM, LLMError

from conftest import SLIDE_BOX as BOX


def _answer(box):
    return json.dumps({"box": box, "layout": "slide box with branding around it"})


def test_snaps_a_rough_model_box_to_the_slide_edges(video, tmp_path):
    # The model's box is a few percent off on every side.
    llm = FakeLLM([_answer([0.17, 0.08, 0.95, 0.78])])

    crop = auto_crop(video, tmp_path, llm)

    w, h, x, y = map(int, crop.split(":"))
    assert abs(x - BOX["x"]) <= 3 and abs(y - BOX["y"]) <= 3
    assert abs(w - BOX["w"]) <= 6 and abs(h - BOX["h"]) <= 6
    prompt, files = llm.calls[0]
    assert len(files) == 8 and all(f.suffix == ".jpg" for f in files)
    assert json.loads((tmp_path / "crop" / "crop.json").read_text())["crop"] == crop
    assert (tmp_path / "crop" / "preview.jpg").exists()
    assert not list((tmp_path / "crop").glob("frame_*.jpg"))


def test_null_box_means_full_frame(video, tmp_path):
    assert auto_crop(video, tmp_path, FakeLLM([_answer(None)])) is None
    assert json.loads((tmp_path / "crop" / "crop.json").read_text())["crop"] is None


@pytest.mark.parametrize("answer", [LLMError("claude not found"), "no json here", _answer([0.1, 0.1, 0.15, 0.9])])
def test_failures_fall_back_to_full_frame_without_caching(video, tmp_path, answer):
    assert auto_crop(video, tmp_path, FakeLLM([answer])) is None
    assert not (tmp_path / "crop" / "crop.json").exists()
