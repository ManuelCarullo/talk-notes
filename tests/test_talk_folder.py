import json

import pytest

from talk_notes.source import Meta
from talk_notes.talk_folder import MANIFEST, TalkFolder


class Counter:
    def __init__(self, value):
        self.value, self.calls = value, 0

    def __call__(self):
        self.calls += 1
        return self.value


def test_folder_name_and_meta(tmp_path):
    folder = TalkFolder.for_talk(tmp_path, Meta(title="Hello, World!", id="x1"))
    assert folder.root == tmp_path / "hello-world-x1"
    assert json.loads((folder.root / "meta.json").read_text())["title"] == "Hello, World!"
    assert TalkFolder.for_talk(tmp_path, Meta(title="T"), name="custom").root == tmp_path / "custom"


def test_reuses_result_while_params_are_unchanged(tmp_path):
    compute = Counter([{"text": "hi"}])
    TalkFolder(tmp_path).cached("transcript", {"model": "small"}, compute)
    assert TalkFolder(tmp_path).cached("transcript", {"model": "small"}, compute) == [{"text": "hi"}]
    assert compute.calls == 1
    TalkFolder(tmp_path).cached("transcript", {"model": "medium"}, compute)
    assert compute.calls == 2
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    assert manifest["steps"]["transcript"]["params"] == {"model": "medium"}


def test_redo_forces_a_step(tmp_path):
    compute = Counter("report\n")
    TalkFolder(tmp_path).cached("report", {}, compute)
    TalkFolder(tmp_path, redo={"report"}).cached("report", {}, compute)
    assert compute.calls == 2
    assert (tmp_path / "report.md").read_text() == "report\n"


def test_missing_result_file_is_recomputed(tmp_path):
    compute = Counter([1])
    TalkFolder(tmp_path).cached("slides", {}, compute)
    (tmp_path / "slides.json").unlink()
    TalkFolder(tmp_path).cached("slides", {}, compute)
    assert compute.calls == 2


def test_failed_step_is_not_recorded(tmp_path):
    assert TalkFolder(tmp_path).cached("crop", {"crop": "auto"}, lambda: None) is None
    compute = Counter({"crop": "10:10:0:0"})
    assert TalkFolder(tmp_path).cached("crop", {"crop": "auto"}, compute) == {"crop": "10:10:0:0"}
    assert compute.calls == 1


def test_crop_lives_in_the_manifest(tmp_path):
    TalkFolder(tmp_path).cached("crop", {"crop": "auto"}, lambda: {"crop": "1:1:0:0", "layout": "x"})
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    assert manifest["steps"]["crop"]["value"] == {"crop": "1:1:0:0", "layout": "x"}


def test_adopts_results_from_folders_without_a_manifest(tmp_path):
    (tmp_path / "transcript.json").write_text('[{"text": "old"}]')
    (tmp_path / "crop").mkdir()
    (tmp_path / "crop" / "crop.json").write_text('{"crop": "8:8:0:0"}')
    never = Counter(None)

    folder = TalkFolder(tmp_path)
    assert folder.cached("transcript", {"model": "small"}, never) == [{"text": "old"}]
    assert folder.cached("crop", {"crop": "auto"}, never) == {"crop": "8:8:0:0"}
    assert never.calls == 0
    assert not (tmp_path / "crop" / "crop.json").exists()  # migrated into the manifest

    # From now on the manifest decides: changed params redo the step.
    compute = Counter([{"text": "new"}])
    assert TalkFolder(tmp_path).cached("transcript", {"model": "medium"}, compute) == [{"text": "new"}]


def test_unknown_redo_step_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown step"):
        TalkFolder(tmp_path, redo={"slide"})


def test_adopted_result_made_with_other_params_is_redone(tmp_path):
    (tmp_path / "slides.json").write_text('[{"index": 1}]')
    compute = Counter([{"index": 1}, {"index": 2}])
    folder = TalkFolder(tmp_path)
    assert folder.cached("slides", {"crop": "8:8:0:0"}, compute, legacy_params={"crop": None}) == compute.value
    assert compute.calls == 1 and folder.was_adopted("slides")


def test_adopted_result_with_matching_legacy_params_is_reused(tmp_path):
    (tmp_path / "slides.json").write_text('[{"index": 1}]')
    never = Counter(None)
    assert TalkFolder(tmp_path).cached("slides", {"crop": None}, never, legacy_params={"crop": None}) == [{"index": 1}]
    assert never.calls == 0


def test_results_round_trip_non_ascii_text(tmp_path):
    """Text files are UTF-8 on every platform, not the locale's encoding (cp1252 on Windows)."""
    folder = TalkFolder.for_talk(tmp_path, Meta(title="Grüße → 東京", id="x1"))
    folder.cached("report", {}, lambda: "Ökonomie – “quoted” → 日本語\n")
    again = TalkFolder(folder.root)
    assert again.cached("report", {}, lambda: "recomputed") == "Ökonomie – “quoted” → 日本語\n"
    assert json.loads((folder.root / "meta.json").read_text(encoding="utf-8"))["title"] == "Grüße → 東京"
