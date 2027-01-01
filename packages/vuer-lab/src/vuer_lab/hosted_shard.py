"""One shard of an evaluation, in a container that it has for itself. See ``hosted``."""

import json
import os
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .plans import score_shard
from .playback import FOLDER, MODEL
from .policy_process import PolicyProcess, _is_root

RESULT = "shard.tar.gz"  # the folder of ``score_shard``
SCENE = "scene.tar.gz"  # the files of it that other shards probably have too


def score(plan, shard, attempt, bundle, policy, inputs, out):
    """Run one shard and leave its folder in ``out``.

    ``bundle`` is an archive of the checkout, and ``policy`` and ``inputs`` are files.
    """
    # Another version of vuer-lab may submit this, and the platform compares the text of
    # this function. So everything else is in the one that it calls.
    return _score(plan, shard, attempt, bundle, policy, inputs, out)


def _score(plan, shard, attempt, bundle, policy, inputs, out):
    bundle, out = Path(bundle), Path(out)
    if _is_root():
        _close(PolicyProcess(policy), bundle, out)
    with TemporaryDirectory(dir="/root" if _is_root() else None) as folder:
        folder = Path(folder)
        with tarfile.open(bundle) as archive:
            archive.extractall(folder / "bundle", filter="data")
        score_shard(
            plan,
            shard,
            attempt,
            folder / "bundle",
            policy,
            folder / "run",
            inputs=inputs,
        )
        _send(folder / "run", out)


def _send(run, out):
    """Pack the folder of a shard, with what every start needs of the scene by itself.

    Most tasks have one scene for all starts, so one shard's is enough for the pages.
    """
    starts = [*scene_files(run).values()]
    spare = set.intersection(*starts) if starts else set()
    spare = {os.path.join(".", FOLDER, MODEL, name) for name in spare}
    with tarfile.open(out / RESULT, "w:gz", compresslevel=6) as archive:
        archive.add(run, ".", filter=lambda at: None if at.name in spare else at)
    with tarfile.open(out / SCENE, "w:gz", compresslevel=6) as archive:
        for name in sorted(spare):
            archive.add(run / name, name)


def scene_files(run) -> dict[str, set[str]]:
    """The names of the files that the playback of each start of a shard needs."""
    return {
        at.stem: set(json.loads(at.read_text(encoding="utf-8"))["files"])
        for at in (run / FOLDER).glob("seed-*.json")
    }


def _close(policy, bundle, out):
    """Keep the policy from what the platform has put here for the one who scores it."""
    at = Path(os.environ.get("DREAMLAKE_WORKDIR", "/workspace"))
    mounts = [bundle.parent.parent, out.parent, at / ".output"]
    for folder in filter(Path.is_dir, mounts):
        folder.chmod(0o700)
    kept = [out, *(at / ".output").glob("*"), at / "args.msgpack"]
    if reached := policy.can_reach([bundle, *filter(Path.exists, kept)]):
        how, path, _ = reached[0]
        raise RuntimeError(f"The policy could reach {path} ({how})")
