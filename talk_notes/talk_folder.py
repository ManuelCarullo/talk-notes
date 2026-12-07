"""The output folder of one talk: its layout, and which steps can be reused.

Each step (transcript, crop, slides, report) runs through `cached(step, params, compute)`. The
manifest `talk-notes.json` records the parameters each step ran with; a step runs again when it
has no result, its parameters changed, or it is named in `--redo`. Steps include the results of
the steps they depend on in their parameters (slides include the crop, the report hashes
talk.md and the slide images), so a redone step that changes its result also redoes the steps
after it.
"""

import json
import shutil
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from talk_notes.source import Meta
from talk_notes.util import log, slugify

MANIFEST = "talk-notes.json"
VERSION = 1
STEPS = ("transcript", "crop", "slides", "report")
# Where each step's result is stored; None means inside the manifest.
FILES = {"transcript": "transcript.json", "crop": None, "slides": "slides.json", "report": "report.md"}
LEGACY_CROP = Path("crop") / "crop.json"


class TalkFolder:
    def __init__(self, root: Path, redo: set[str] = frozenset()):
        unknown = set(redo) - set(STEPS)
        if unknown:
            raise ValueError(f"unknown step(s) for --redo: {', '.join(sorted(unknown))}")
        self.root = root
        self.redo = set(redo)
        root.mkdir(parents=True, exist_ok=True)
        path = root / MANIFEST
        # A folder written before the manifest existed: take over its results instead of redoing them.
        self._adopting = not path.exists()
        self._manifest = (json.loads(path.read_text(encoding="utf-8")) if path.exists()
                          else {"version": VERSION, "steps": {}})
        self._adopted: set[str] = set()

    @classmethod
    def for_talk(cls, out: Path, meta: Meta, name: str | None = None, redo: set[str] = frozenset()) -> "TalkFolder":
        name = name or slugify(meta.title) + (f"-{meta.id}" if meta.id else "")
        folder = cls((out / name).resolve(), redo)
        (folder.root / "meta.json").write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")
        return folder

    # --- layout -----------------------------------------------------------------------------

    @property
    def media_dir(self) -> Path:
        """Downloaded audio and video; deleted by `finish` unless kept."""
        return self.root / "media"

    @property
    def slides_dir(self) -> Path:
        return self.root / "slides"

    @property
    def crop_dir(self) -> Path:
        return self.root / "crop"

    @property
    def talk_md(self) -> Path:
        return self.root / "talk.md"

    @property
    def report_md(self) -> Path:
        return self.root / FILES["report"]

    def relative(self, path: Path) -> str:
        return Path(path).resolve().relative_to(self.root).as_posix()

    # --- caching ----------------------------------------------------------------------------

    def was_adopted(self, step: str) -> bool:
        """Whether this run took the step's result over from a folder without a manifest."""
        return step in self._adopted

    def cached(self, step: str, params: dict, compute: Callable[[], Any], legacy_params: dict | None = None) -> Any:
        """The step's stored result if still valid, else `compute()`'s result, stored.

        If `compute` returns None, the step failed: nothing is stored, so the next run retries.
        `legacy_params` are what a result found in a folder without a manifest was made with, when
        that differs from `params`; the result is then recorded with them and redone.
        """
        params = json.loads(json.dumps(params))  # normalise (tuples, paths) to what the manifest holds
        entry = self._manifest["steps"].get(step)
        if step not in self.redo:
            if entry is None and self._adopting and self._has_legacy_result(step):
                old = json.loads(json.dumps(legacy_params)) if legacy_params is not None else params
                value = self._load_legacy(step)
                self._record(step, old, value)
                self._adopted.add(step)
                if old == params:
                    log(f"  Reusing the existing {step} from before talk-notes.json")
                    return value
                log(f"  Redoing the existing {step}: it was made with different options")
            elif entry is not None and entry["params"] == params and self._has_result(step):
                return self._load(step, entry)
        value = compute()
        if value is None:
            return None
        self._record(step, params, value)
        return value

    def _has_result(self, step: str) -> bool:
        file = FILES[step]
        return file is None or (self.root / file).exists()

    def _has_legacy_result(self, step: str) -> bool:
        if step == "crop":
            return (self.root / LEGACY_CROP).exists()
        return (self.root / FILES[step]).exists()

    def _load(self, step: str, entry: dict) -> Any:
        file = FILES[step]
        if file is None:
            return entry["value"]
        text = (self.root / file).read_text(encoding="utf-8")
        return json.loads(text) if file.endswith(".json") else text

    def _load_legacy(self, step: str) -> Any:
        if step == "crop":
            legacy = self.root / LEGACY_CROP
            value = json.loads(legacy.read_text(encoding="utf-8"))
            legacy.unlink()
            return value
        return self._load(step, {})

    def _record(self, step: str, params: dict, value: Any) -> None:
        file = FILES[step]
        entry = {"params": params, "finished": datetime.now(UTC).isoformat(timespec="seconds")}
        if file is None:
            entry["value"] = value
        else:
            path = self.root / file
            path.write_text(json.dumps(value, indent=2) if file.endswith(".json") else value, encoding="utf-8")
        self._manifest["steps"][step] = entry
        self._manifest["version"] = VERSION
        (self.root / MANIFEST).write_text(json.dumps(self._manifest, indent=2) + "\n", encoding="utf-8")

    def finish(self, keep_media: bool) -> None:
        if not keep_media:
            shutil.rmtree(self.media_dir, ignore_errors=True)
