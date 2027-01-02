"""Run a trusted, pinned policy-package/1 release using injected kinematics."""

import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .compatibility import _verified_files


def load_policy(package, *, digest: str, provider: dict, kinematics):
    """Verify the package and provider before importing a trusted Python policy.

    Pass a manifest SHA-256 hex digest obtained from a trusted source. Code
    executes in this process with the caller's privileges. Supply an environment
    with the release dependencies already installed. The factory must consume
    assets during construction, since its verified directory is temporary.
    """
    manifest, files = _verified_files(package, digest=digest, provider=provider)
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    if manifest.get("python", version) != version:
        raise ValueError(f"Expected Python {manifest['python']}, got {version}")
    for method in ("pose", "solve"):
        if not callable(getattr(kinematics, method, None)):
            raise TypeError(f"Missing kinematics.{method}")

    # Import only the verified snapshot, excluding any adjacent modules or
    # bytecode caches in the original directory.
    with TemporaryDirectory(prefix="vuer-lab-policy-") as directory:
        root = Path(directory)
        for name, contents in files.items():
            (root / name).write_bytes(contents)
        spec = importlib.util.spec_from_file_location(
            f"_vuer_policy_{root.name.replace('-', '_')}", root / "policy.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            return module.load_policy(root, kinematics=kinematics)
        finally:
            sys.modules.pop(spec.name, None)
