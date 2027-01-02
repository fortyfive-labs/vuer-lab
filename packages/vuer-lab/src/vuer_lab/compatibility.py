"""Compare JSON declarations without importing policy or simulator code."""

import json
import math
from hashlib import sha256
from pathlib import Path


def check_contract(manifest, provider):
    if manifest.get("format") != "policy-package/1":
        raise ValueError("Expected policy-package/1")
    required = manifest.get("requires")
    if (
        not isinstance(required, dict)
        or not isinstance(required.get("interface"), str)
        or not required["interface"]
    ):
        raise ValueError("Missing requires.interface")
    errors = []

    def compare(expected, actual, path):
        if isinstance(expected, dict) and isinstance(actual, dict):
            for key, value in expected.items():
                field = f"{path}.{key}" if path else key
                if key not in actual:
                    errors.append(f"{field} missing")
                else:
                    compare(value, actual[key], field)
        elif (
            isinstance(expected, list)
            and isinstance(actual, list)
            and len(expected) == len(actual)
        ):
            for i, value in enumerate(expected):
                compare(value, actual[i], f"{path}[{i}]")
        elif type(expected) in (int, float) and type(actual) in (int, float):
            if not math.isfinite(expected) or expected != actual:
                errors.append(f"{path} expected {expected}, got {actual}")
        elif type(expected) is not type(actual) or expected != actual:
            errors.append(f"{path} expected {expected!r}, got {actual!r}")

    compare(required, provider, "")
    return errors


def _verified_files(package, *, digest, provider):
    """Return verified bytes so the loader never reopens mutable package files."""
    package = Path(package)
    files = {}

    def read(name, pin):
        path = package / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{name} must be a regular file")
        data = path.read_bytes()
        if sha256(data).hexdigest() != pin:
            raise ValueError(f"{name} SHA-256 mismatch")
        files[name] = data
        return data

    manifest = json.loads(read("manifest.json", digest))
    if not isinstance(manifest, dict) or not isinstance(provider, dict):
        raise TypeError("Expected a JSON manifest and provider object")
    errors = check_contract(manifest, provider)
    if errors:
        raise ValueError("\n".join(errors))
    if manifest.get("entry") != "policy.py:load_policy":
        raise ValueError("Expected policy.py:load_policy")
    pins = manifest.get("files_sha256")
    if not isinstance(pins, dict):
        raise TypeError("Expected files_sha256")
    for name in ("policy.py", "params.json", "requirements.lock", "smoke.json"):
        if name not in pins:
            raise ValueError(f"Missing files_sha256 entry for {name}")
    for name, pin in pins.items():
        if (
            Path(name).name != name
            or "\\" in name
            or name in ("", "..", "manifest.json")
        ):
            raise ValueError(f"Expected a flat policy package filename, got {name!r}")
        read(name, pin)
    return manifest, files


def verify_package(package, *, digest: str, provider: dict) -> dict:
    """Check the pinned manifest, declared payloads and provider without imports.

    Supply the SHA-256 hex digest of manifest.json from a trusted release record.
    This verifies file integrity and declarations only. It does not install or
    check dependencies, run a policy or measure the provider's calibration.
    """
    manifest, _ = _verified_files(package, digest=digest, provider=provider)
    return manifest
