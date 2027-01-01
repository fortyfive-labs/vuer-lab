"""Keep what a browser needs to play an episode back: where everything was, and the scene.

Each start has ``NAME.npy``, one row for each step, and ``NAME.json``, which tells what the
numbers move. The scenes are in ``model/``.
"""

import json
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np

from . import mujoco_scene as scenes

FOLDER, MODEL = "playback", "model"  # in the folder of a run
MOST = 10 * scenes.BUDGET  # bytes of all scenes, if every start has another one
SPARE = 100_000_000  # bytes on the disk that are not for a playback, but for the ledger


class Track:
    """Writes down where everything is at every step, and the scene.

    The score never depends on it. If something goes wrong, there is a warning, and this
    start and the later ones have no playback.
    """

    def __init__(self, folder):
        self.folder, self.off, self.size = Path(folder), False, None
        self.export, self.about, self.rows = scenes.Exporter(), None, []

    def __call__(self, scene, step):
        """Look at the scene after a step. Step 0 is the start, before the policy acts."""
        if self.off:
            return
        try:
            if step == 0:
                self._start(scene)
            if self.about:
                self.rows.append(scenes.where(scene.data, *self.columns))
                self.changes = self.changes or scenes.looks(scene.model) != self.looks
        except Exception as error:
            self._stop(error)

    def save(self, name):
        """Keep the episode that has just ended."""
        if self.off or not self.about:
            return
        try:
            solid = scenes.stamp(self.model, "hfield_data")
            if self.changes or solid != self.solid:
                self.about["hidden"].append("changes")
            np.save(self.folder / f"{name}.npy", np.stack(self.rows))
            text = json.dumps(self.about)
            (self.folder / f"{name}.json").write_text(text, encoding="utf-8")
        except Exception as error:
            self._stop(error)
        self.about, self.rows, self.model = None, [], None

    def _start(self, scene):
        self.about, self.rows = None, []
        model, data = getattr(scene, "model", None), getattr(scene, "data", None)
        if type(model).__name__ != "MjModel" or type(data).__name__ != "MjData":
            self.off = True  # another simulator
            return
        files = self.export(model)
        if self.size is None:  # the policy must not see where a start begins
            self.folder.mkdir(mode=0o700, parents=True)
            self.size = 0
            (self.folder / MODEL).mkdir()
        new = {k: v for k, v in files.items() if not (self.folder / MODEL / k).exists()}
        size = sum(map(len, new.values()))
        if self.size + size > MOST:
            raise ValueError("each start has another scene")
        if shutil.disk_usage(self.folder).free < size + SPARE:
            raise OSError("there is not enough space on the disk")
        for name, data in new.items():
            (self.folder / MODEL / name).write_bytes(data)
        self.size += size
        if (first := next(iter(files))) in new:
            scenes.open_scene(self.folder / MODEL / first)
        self.columns, self.looks = scenes.columns(model), scenes.looks(model)
        self.model, self.changes = model, False
        self.solid = scenes.stamp(model, "hfield_data")
        self.about = {
            "files": list(files),
            "channels": scenes.channels(model),
            "camera": scenes.camera(model, scenes.at_rest(model)),
            "away": len(self.export.away),
            "hidden": scenes.not_shown(model),
        }

    def _stop(self, error):
        self.off = True
        if isinstance(error, OSError) and self.size is not None:
            shutil.rmtree(self.folder, ignore_errors=True)  # for the ledger
            tell(f"No playback of this run: {error!r}")
        else:
            tell(f"No playback from this start on: {error!r}")


def tell(text):
    """Warn, but never raise, also not if all warnings are errors."""
    try:
        warnings.warn(text, stacklevel=4)
    except Warning:
        print(f"Warning: {text}", file=sys.stderr)
