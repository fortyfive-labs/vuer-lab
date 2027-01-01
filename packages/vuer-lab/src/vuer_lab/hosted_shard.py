"""One shard of an evaluation, in a container that it has for itself. See ``hosted``."""

import json
import os
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .playback import FOLDER, MODEL
from .plans import score_shard
from .policy_process import PolicyProcess, _is_root

RESULT = "shard.tar.gz"  # the folder of ``score_shard``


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
        _send(folder / "run", shard, out / RESULT)


def _send(run, shard, to):
    """Pack the folder of a shard, without the scene that the first one sends.

    Most tasks have one scene for all starts. A file of a scene counts as such if every
    start of this shard has it, and there are several.
    """
    starts = [
        set(json.loads(at.read_text(encoding="utf-8"))["files"])
        for at in (run / FOLDER).glob("seed-*.json")
    ]
    spare = set.intersection(*starts) if shard and len(starts) > 1 else ()
    spare = {os.path.join(".", FOLDER, MODEL, name) for name in spare}
    with tarfile.open(to, "w:gz", compresslevel=6) as archive:
        archive.add(run, ".", filter=lambda at: None if at.name in spare else at)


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
