"""Run the trials of ``play`` and ``agentic`` on DreamLake's compute.

The run config says which machine. The bundle says which packages. The files of the bundle
and of the policy are kept once in your private Source ``evaluation-files``.
"""

import contextlib
import functools
import hashlib
import inspect
import json
import re
import shlex
import shutil
import tarfile
from dataclasses import replace
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

from .loading import Env, Policy, requirements

NEEDS = "/tmp/vuer-lab-requirements.txt"


def run_config(on):
    """A ``RunConfig``, or the one that a YAML file or a mapping describes."""
    from dreamlake.lakeshore import RunConfig

    if isinstance(on, RunConfig):
        return on
    if isinstance(on, (str, Path)):
        from .hosted import read_config

        on = read_config(on)
    return RunConfig(**on)


def placement(provider=None, *, queue=None, config=None, on=None):
    """Resolve a compute connection or a run config. None means local execution."""
    if provider is not None and on is not None:
        raise ValueError("Choose either provider= or on=, not both")
    if queue is not None and (provider is not None or on is not None):
        raise ValueError("Choose either provider= (alias on=) or queue=, not both")
    if queue is not None and (
        not isinstance(queue, str) or not queue.strip() or queue != queue.strip() or "/" in queue
    ):
        raise ValueError("queue= needs a queue name, such as 'default'")
    target = provider if provider is not None else on
    if target is None and config is None and queue is None:
        return None

    # Paths remain paths. Only the namespace/connection spelling selects a mount.
    mount = (
        isinstance(target, str)
        and not target.lower().endswith((".yaml", ".yml"))
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}/[^/\s]+", target)
        and not Path(target).is_file()
    )
    if target is not None and not mount:
        if isinstance(target, str) and not (
            target.lower().endswith((".yaml", ".yml")) or Path(target).is_file()
        ):
            raise ValueError("Use namespace/connection or a run config file for provider=")
        if config is not None:
            raise ValueError("Supply a run config only once, with config= or provider=")
        config = target
    cfg = run_config({} if config is None else config)
    if "queue" in cfg.extras:
        raise ValueError("Pass queue= separately from the run config")
    if not mount:
        return cfg
    if cfg.compute is not None and cfg.compute != target:
        raise ValueError("provider= and config.compute select different connections")
    return replace(cfg, compute=target)


def run_there(on, function, env: Env, policy, starts, *rest, queue=None):
    """What ``function(env, policy, starts, *rest)`` returns, a list with one item for each
    start, from the machines that ``on`` describes.

    Each start is a run of its own, so they go on at the same time if there is room.
    Returns an awaitable if it is an async function.
    """
    import dreamlake.lakeshore as dls

    config, lake = run_config(on), _lake()
    about, (files, who) = _describe(env), _send_policy(lake, policy)

    # These two go with the run as they are, with the agent and its tools in them.
    def there(start, bundle, files):
        with _unpacked(bundle, about, files, who) as here:
            return function(*here, [start], *rest)

    async def there_async(start, bundle, files):
        with _unpacked(bundle, about, files, who) as here:
            return await function(*here, [start], *rest)

    extras = ["agentic"] if isinstance(getattr(who, "harness", None), str) else []
    options = {} if queue is None else {"queue": queue}
    run = dls.udf(config=_with_software(config, env.folder, extras), **options)
    sent = {"bundle": _keep(lake, env.folder), "files": files}
    if inspect.iscoroutinefunction(function):
        return _wait_for(run(there_async), starts, sent)
    if len(starts) == 1:  # the only one shows what it prints
        return run(there).remote(*starts, **sent)
    return [one for (one,) in run(there).map(starts, kwargs=sent)]


async def _wait_for(there, starts, sent):
    if len(starts) == 1:
        return await there.remote(*starts, **sent)
    return [one async for (one,) in there.map(starts, kwargs=sent)]


def _lake():
    from dreamlake.lakeshore.login import account, default_namespace

    from .hosted import DreamLake

    return DreamLake(default_namespace(account()))


def _with_software(config, folder, extras=()):
    """The run config with what every trial needs. The machine stays the one you chose."""
    lines = shlex.join(software(folder, extras))
    return replace(
        config,
        root=True,  # so that the policy can be another user
        keep_files=False,
        run_setup=[
            f"printf '%s\\n' {lines} > {NEEDS}",
            f"uv pip install --system -q -r {NEEDS}",
            *config.run_setup,
        ],
    )


def software(folder, extras=()) -> list[str]:
    """What a container must have: this Vuer Lab, and the packages of the bundle."""
    lab = f"[{','.join(extras)}]" if extras else ""
    return [_same_here("vuer-lab", lab), _same_here("vuer-env"), *requirements(folder)]


def _same_here(name, extras="") -> str:
    """This version, or this commit if it was installed from one."""
    here = distribution(name)
    about = json.loads(here.read_text("direct_url.json") or "{}")
    if commit := about.get("vcs_info", {}).get("commit_id"):
        place = f"#subdirectory={at}" if (at := about.get("subdirectory")) else ""
        return f"{name}{extras} @ git+{about['url']}@{commit}{place}"
    return f"{name}{extras}=={here.version}"


def _keep(lake, folder):
    """Keep a folder under the digest of its files, and return the place of its archive."""
    import dreamlake.lakeshore as dls

    from .hosted import FILES, pack

    with TemporaryDirectory() as made:
        archive = Path(made) / "files.tar.gz"
        pack(Path(folder), archive)
        digest = f"sha256:{hashlib.sha256(archive.read_bytes()).hexdigest()}"
        lake.keep(digest, archive.name, functools.partial(shutil.copyfile, archive))
    return dls.Source(f"{lake.owner}/{FILES}/{digest[7:23]}/{archive.name}")


def _describe(env):
    return {key: value for key, value in vars(env).items() if key != "folder"}


def _send_policy(lake, policy):
    """The archive with the files of a policy, if it has files, and the rest as data."""
    if not isinstance(policy, Policy):
        return None, policy  # an agent
    with TemporaryDirectory() as made:
        folder, inputs, paths = Path(made), {}, {}
        for key, value in policy.inputs.items():
            if isinstance(value, Path):
                paths[key] = f"inputs/{key}/{value.name}"
                _copy(value, folder / paths[key])
            else:
                inputs[key] = value
        if policy.file:
            _copy(policy.file, folder / "policy.py")
        files = _keep(lake, folder) if any(folder.iterdir()) else None
    about = {"source": policy.source, "inputs": inputs, "paths": paths}
    return files, about | {"file": "policy.py" if policy.file else None}


def _copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    (shutil.copytree if source.is_dir() else shutil.copyfile)(source, target)


@contextlib.contextmanager
def _unpacked(bundle, env, files, policy):
    """The descriptions again, with folders that exist on this machine."""
    with TemporaryDirectory() as made:
        folder = Path(made)
        for name, archive in (("bundle", bundle), ("policy", files)):
            if archive is not None:
                with tarfile.open(archive) as packed:
                    packed.extractall(folder / name, filter="data")
        made_env = Env.__new__(Env)
        vars(made_env).update(env, folder=folder / "bundle")
        if isinstance(policy, dict) and "paths" in policy:
            at = folder / "policy"
            inputs = policy["inputs"] | {k: at / v for k, v in policy["paths"].items()}
            file = at / policy["file"] if policy["file"] else None
            policy = Policy(policy["source"], file, inputs)
        yield made_env, policy
