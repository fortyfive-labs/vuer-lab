"""A synthetic release, built and loaded without a source checkout."""

import json
from hashlib import sha256
from types import SimpleNamespace

import pytest

from vuer_lab.compatibility import verify_package
from vuer_lab.policy_package import load_policy


@pytest.fixture
def release(tmp_path, monkeypatch):
    package = tmp_path / "release"
    package.mkdir()
    # An import marker distinguishes preflight failure from factory failure.
    (package / "policy.py").write_text(
        """import json
from pathlib import Path
Path('imported').touch()

def load_policy(root, *, kinematics):
    value = json.loads((root / 'params.json').read_text())['gain']
    return lambda x: kinematics.solve(value * kinematics.pose(x))
"""
    )
    (package / "params.json").write_text('{"gain": 2}')
    (package / "smoke.json").write_text('{"input": 3, "output": 7}')
    (package / "requirements.lock").write_text("")
    provider = {"interface": "toy/1", "calibration": {"baseline_m": 0.064}}
    manifest = {
        "format": "policy-package/1",
        "entry": "policy.py:load_policy",
        "requires": provider,
        "files_sha256": {
            p.name: sha256(p.read_bytes()).hexdigest() for p in package.iterdir()
        },
    }
    data = json.dumps(manifest).encode()
    (package / "manifest.json").write_bytes(data)
    elsewhere = tmp_path / "outside"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    inputs = {
        "package": package,
        "digest": sha256(data).hexdigest(),
        "provider": provider,
    }
    kin = SimpleNamespace(pose=lambda x: x, solve=lambda x: x + 1)
    return inputs, kin, elsewhere / "imported"


def test_explicit_trusted_load(release):
    inputs, kin, marker = release
    assert verify_package(**inputs)["requires"] == inputs["provider"]
    assert not marker.exists()
    policy = load_policy(**inputs, kinematics=kin)
    assert marker.exists()
    assert policy(3) == 7


def test_reject_before_import(release):
    inputs, kin, marker = release
    inputs["provider"]["calibration"]["baseline_m"] = 0.06
    with pytest.raises(ValueError, match="calibration.baseline_m"):
        load_policy(**inputs, kinematics=kin)
    inputs["provider"]["calibration"]["baseline_m"] = 0.064
    with pytest.raises(TypeError, match="kinematics.pose"):
        load_policy(**inputs, kinematics=None)
    assert not marker.exists()


@pytest.mark.parametrize(
    "name",
    ["manifest.json", "policy.py", "params.json", "requirements.lock", "smoke.json"],
)
def test_modified_file(release, name):
    inputs, kin, marker = release
    (inputs["package"] / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_policy(**inputs, kinematics=kin)
    assert not marker.exists()


def test_symlink(release):
    inputs, kin, marker = release
    params = inputs["package"] / "params.json"
    external = params.rename(marker.parent / "outside.json")
    params.symlink_to(external)
    with pytest.raises(ValueError, match="regular file"):
        load_policy(**inputs, kinematics=kin)
    assert not marker.exists()


@pytest.mark.parametrize("name", ["../outside.py", "/outside.py", "a/b", "a\\b", "manifest.json"])
def test_reject_non_payload_names(release, name):
    inputs, kin, marker = release
    path = inputs["package"] / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["files_sha256"][name] = "0" * 64
    path.write_text(json.dumps(manifest))
    inputs["digest"] = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="flat policy package"):
        load_policy(**inputs, kinematics=kin)
    assert not marker.exists()


def test_python_version_before_import(release):
    inputs, kin, marker = release
    path = inputs["package"] / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["python"] = "0.0"
    path.write_text(json.dumps(manifest))
    inputs["digest"] = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Expected Python"):
        load_policy(**inputs, kinematics=kin)
    assert not marker.exists()
