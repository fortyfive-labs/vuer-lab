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


class Track:
    """Writes down where everything is at every step, and the scene.

    The score never depends on it. If something goes wrong, there is a warning and no
    playback.
    """

    def __init__(self, folder):
        self.folder, self.off, self.size = Path(folder), False, 0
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
            if self.changes:
                self.about["hidden"].append("changes")
            np.save(self.folder / f"{name}.npy", np.stack(self.rows))
            text = json.dumps(self.about)
            (self.folder / f"{name}.json").write_text(text, encoding="utf-8")
        except Exception as error:
            self._stop(error)
        self.about, self.rows = None, []

    def _start(self, scene):
        self.about, self.rows = None, []
        model, data = getattr(scene, "model", None), getattr(scene, "data", None)
        if type(model).__name__ != "MjModel" or type(data).__name__ != "MjData":
            self.off = True  # another simulator
            return
        import mujoco

        files = self.export(model)
        if not self.folder.exists():  # it tells where a start begins
            self.folder.mkdir(mode=0o700, parents=True)
            (self.folder / MODEL).mkdir()
        new = {k: v for k, v in files.items() if not (self.folder / MODEL / k).exists()}
        self.size += sum(map(len, new.values()))
        if self.size > MOST:
            self.off = True
            tell("No playback of the later starts: each one has another scene")
            return
        for name, data in new.items():
            (self.folder / MODEL / name).write_bytes(data)
        if (first := next(iter(files))) in new:  # can it be opened?
            mujoco.MjModel.from_xml_path(str(self.folder / MODEL / first))
        self.columns, self.looks = scenes.columns(model), scenes.looks(model)
        self.changes = False
        self.about = {
            "files": list(files),
            "channels": scenes.channels(model),
            "camera": scenes.camera(model, scenes.at_rest(model)),
            "away": len(self.export.away),
            "hidden": scenes.not_shown(model),
        }

    def _stop(self, error):
        self.off = True
        shutil.rmtree(self.folder, ignore_errors=True)  # the ledger may need the space
        tell(f"No playback of this run: {error!r}")


def tell(text):
    """Warn, but never raise, also not if all warnings are errors."""
    try:
        warnings.warn(text, stacklevel=4)
    except Warning:
        print(f"Warning: {text}", file=sys.stderr)
