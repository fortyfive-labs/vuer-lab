"""Unroll a task policy and optionally publish a recording."""

import json
import subprocess
import tempfile
from pathlib import Path


def destination(value):
    source, sep, path = value.partition("/")
    if (
        not sep
        or not source
        or source.startswith("-")
        or any(
            part in ("", ".", "..") or part.strip() != part or "\\" in part
            for part in value.split("/")
        )
    ):
        raise ValueError("Expected SOURCE/PATH, for example runs/episodes/trial-01")
    return source, path


def unroll(
    bundle,
    *,
    policy=None,
    seed=0,
    target=None,
    namespace=None,
    directory=None,
    task=None,
    robot="arm",
    dash=None,
):
    """Stream to an open Dash run and optionally keep a local or Source copy."""
    bundle = Path(bundle)
    if namespace and not target:
        raise ValueError("--namespace requires --target")
    if target:
        source, path = destination(target)

    index = json.loads((bundle / ".dreamlake/bundle-index.json").read_text())
    from .task_recording import run_task

    demo, metrics = run_task(
        bundle,
        task,
        policy,
        seed,
        index,
        robot,
        dash=dash,
        save=bool(target or directory),
    )
    result = dict(metrics)
    if target or directory:
        demo.metadata.update(entry=index["ref"], effective_hash=index["effectiveHash"])
        folder = (
            Path(directory)
            if directory
            else Path(tempfile.mkdtemp(prefix="unroll-", dir=".")) / "episode"
        )
        demo.save(folder)
        result["directory"] = str(folder)
    if target:
        cmd = [
            "dl",
            "source",
            "upload",
            str(folder),
            "--recursive",
            f"--source={source}",
            f"--to={path}",
        ]
        if namespace:
            cmd.append(f"--namespace={namespace}")
        try:
            subprocess.run(cmd, check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError(
                f"Upload failed. Recording retained at {folder}: {error}"
            ) from error
        result["target"] = target
    return result
