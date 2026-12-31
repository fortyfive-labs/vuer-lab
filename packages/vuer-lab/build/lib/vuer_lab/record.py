"""Named trajectories for simulated environments. Storage is optional.

As in rigs.record, row i contains the measured state and the controls held
until row i+1. The last row is a measurement, not an extra action interval.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from vuer_env.playback import playback, ticks


def _storage():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        import yaml
    except ImportError as exc:
        raise ImportError("Install vuer-lab[record] for Parquet and YAML") from exc
    return pa, pq, yaml


class Recorder:
    """Capture independent copies of fixed-width numeric channels."""

    def __init__(self, *, metadata=None, dtype=np.float64):
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.float32, np.float64):
            raise ValueError("Expected float32 or float64")
        self.metadata = dict(metadata or {})
        self._times = []
        self._rows = []

    def add(self, frame: Mapping, time: float):
        time = float(time)
        if not np.isfinite(time) or (self._times and time <= self._times[-1]):
            raise ValueError("Frame times must be finite and strictly increasing")
        row = {}
        for name, values in frame.items():
            if not isinstance(name, str) or not name or name == "time":
                raise ValueError(f"Invalid channel name {name!r}")
            vector = np.array(values, dtype=self.dtype, copy=True).ravel()
            if not vector.size or not np.isfinite(vector).all():
                raise ValueError(f"Invalid values for {name}")
            row[name] = vector
        if not row or (self._rows and _widths(row) != _widths(self._rows[0])):
            raise ValueError(
                "Expected a nonempty frame with consistent channels and widths"
            )
        self._times.append(time)
        self._rows.append(row)

    def recording(self):
        if not self._rows:
            raise ValueError("Nothing recorded")
        columns = {k: np.stack([r[k] for r in self._rows]) for k in self._rows[0]}
        return Recording(np.array(self._times), columns, self.metadata.copy())

    def save(self, directory):
        return self.recording().save(directory)


def _widths(row):
    return {k: v.size for k, v in row.items()}


@dataclass
class Recording:
    """One common clock and one matrix [frame, component] per named channel."""

    times: np.ndarray
    columns: dict[str, np.ndarray]
    metadata: dict

    def __post_init__(self):
        if (
            self.times.ndim != 1
            or not self.times.size
            or not np.isfinite(self.times).all()
            or not (np.diff(self.times) > 0).all()
            or not self.columns
        ):
            raise ValueError("Invalid recording timeline or missing channels")
        for name, values in self.columns.items():
            if (
                not isinstance(name, str)
                or not name
                or name == "time"
                or values.ndim != 2
                or len(values) != len(self)
                or not values.shape[1]
                or values.dtype not in (np.float32, np.float64)
                or not np.isfinite(values).all()
            ):
                raise ValueError(f"Invalid column {name}")

    def __len__(self):
        return len(self.times)

    def select(self, *, entity=(), robot=(), joint=()):
        """Copy the union of exact state keys. A joint key is robot/name."""
        if self.metadata.get("capture") == "observations":
            raise ValueError("Policy observations are not simulation state")
        selected = {}
        slices = {}

        def keys(value):
            return [value] if isinstance(value, str) else value

        for kind, names in (("entities", entity), ("robots", robot)):
            for name in keys(names):
                if not name or "/" in name:
                    raise ValueError(f"Expected a single {kind} key")
                prefix = f"/{kind}/{name}/"
                matches = {
                    k: v
                    for k, v in self.columns.items()
                    if k.startswith(prefix) and not k.endswith("/ctrl")
                }
                if not matches:
                    raise KeyError(prefix)
                selected.update(matches)
        for key in keys(joint):
            arm, sep, name = key.partition("/")
            if not sep or not arm or not name or "/" in name:
                raise ValueError("Expected robot/joint")
            base = f"/robots/{arm}/joints"
            order = self.metadata.get("joint_order", {}).get(arm, [])
            if base not in self.columns or name not in order:
                raise KeyError(key)
            if (
                len(set(order)) != len(order)
                or len(order) != self.columns[base].shape[1]
            ):
                raise ValueError(f"Invalid joint order for {arm}")
            idx = order.index(name)
            for suffix in ("", ":vel"):
                path = base + suffix
                if path in self.columns and path not in selected:
                    if self.columns[path].shape[1] != len(order):
                        raise ValueError(f"Invalid width for {path}")
                    slices[path, idx] = f"{base}/{name}{suffix}"
                    selected[f"{base}/{name}{suffix}"] = self.columns[path][
                        :, idx : idx + 1
                    ]
        if not selected:
            raise ValueError("Select an entity, robot or joint")
        metadata = dict(self.metadata, capture="state", selected=list(selected))
        if "signals" in metadata:
            from .signals import recording_signals

            bindings = {}
            for key, spec in metadata["signals"].items():
                if spec["column"] in selected:
                    bindings[key] = spec.copy()
                elif (spec["column"], spec.get("index", 0)) in slices:
                    bindings[key] = dict(
                        spec,
                        column=slices[spec["column"], spec.get("index", 0)],
                        width=1,
                        index=0,
                    )
            metadata["signals"] = recording_signals(selected, bindings)
        return Recording(
            self.times.copy(),
            {k: v.copy() for k, v in selected.items()},
            metadata,
        )

    def frame(self, index):
        return {k: v[index].copy() for k, v in self.columns.items()}

    def sample(self, time):
        """Hold the last sample, clamping before and after the trajectory."""
        if not np.isfinite(time):
            raise ValueError("Expected finite sample time")
        return self.frame(max(0, self.times.searchsorted(time, side="right") - 1))

    def actions(self, *channels: str):
        """Yield (named controls, hold duration in seconds) for each interval.

        Use all /ctrl channels by default. Each command is an independent copy.
        The final sample closes the last interval and has no duration of its own.
        This does not restore state or check compatibility with a simulator.
        """
        controls = tuple(k for k in self.columns if k.endswith("/ctrl"))
        keys = channels or controls
        if not keys or any(k not in controls for k in keys):
            raise ValueError(f"Select recorded control channels from {controls}")
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate control channel")
        if len(self) < 2:
            raise ValueError("Need at least two frames")
        for i, dt in enumerate(np.diff(self.times)):
            yield {k: self.columns[k][i].copy() for k in keys}, float(dt)

    def save(self, directory):
        """Write a new trajectory directory. Never overwrite an existing episode."""
        pa, pq, yaml = _storage()
        arrays = {"time": pa.array(self.times, type=pa.float64())}
        schema = {}
        for name, values in self.columns.items():
            width = values.shape[1]
            arrays[name] = pa.FixedSizeListArray.from_arrays(
                pa.array(values.ravel()), width
            )
            schema[name] = {
                "size": width,
                "dtype": values.dtype.name,
                "quantity": "ctrl"
                if name.endswith("/ctrl")
                else (
                    "observation"
                    if self.metadata.get("capture") == "observations"
                    else "state"
                ),
            }
        manifest = yaml.safe_dump(
            {
                "format": "vuer_lab.recording/1",
                "data": {
                    "file": "episode.parquet",
                    "rows": len(self),
                    "time_column": "time",
                },
                "columns": schema,
                "metadata": self.metadata,
            }
        )
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        pq.write_table(pa.table(arrays), directory / "episode.parquet")
        (directory / "composition.yaml").write_text(manifest, encoding="utf-8")
        return directory

    @classmethod
    def open(cls, directory):
        """Read Lab or rigs/1 trajectories without loading or executing a model."""
        pa, pq, yaml = _storage()
        directory = Path(directory)
        manifest = yaml.safe_load(
            (directory / "composition.yaml").read_text(encoding="utf-8")
        )
        if manifest["format"] not in ("rigs.recording/1", "vuer_lab.recording/1"):
            raise ValueError("Unsupported recording format")
        data = manifest["data"]
        if data["file"] != "episode.parquet" or data["time_column"] != "time":
            raise ValueError("Unexpected trajectory layout")
        table = pq.ParquetFile(directory / "episode.parquet").read()
        schema = manifest["columns"]
        if (
            table.num_rows != data["rows"]
            or set(table.column_names) != {"time", *schema}
            or len(table.column_names) != len(schema) + 1
            or "time" in schema
        ):
            raise ValueError("Trajectory and manifest disagree")
        columns = {}
        for name, spec in schema.items():
            col = table.column(name).combine_chunks()
            if (
                not pa.types.is_fixed_size_list(col.type)
                or col.type.list_size != spec["size"]
                or col.null_count
                or col.values.null_count
                or col.type.value_type != pa.from_numpy_dtype(np.dtype(spec["dtype"]))
            ):
                raise ValueError(f"Invalid column layout for {name}")
            columns[name] = (
                col.flatten().to_numpy().reshape(len(col), col.type.list_size)
            )
        return cls(table["time"].to_numpy(), columns, manifest.get("metadata", {}))


class Playback:
    """Bind named channels to a simulation adapter before touching the scene.

    target.channel_sizes maps names to widths. restore_measured receives
    time_s and state. step receives a keyed control mapping and dt_s.
    """

    def __init__(self, recording, target):
        if recording.metadata.get("capture") == "observations":
            raise ValueError("Policy observations are not simulation state")
        self.recording = recording
        self.target = target
        sizes = target.channel_sizes
        self.missing = sorted(set(sizes) - recording.columns.keys())
        self.unused = sorted(recording.columns.keys() - set(sizes))
        self._states = []
        self._actions = []
        for name, values in recording.columns.items():
            if name not in sizes:
                continue
            if sizes[name] != values.shape[1]:
                raise ValueError(f"Width mismatch for {name}")
            (self._actions if name.endswith("/ctrl") else self._states).append(name)
        if not self._states:
            raise ValueError("No matching measured state")

    def _state(self, i):
        return {
            "time_s": float(self.recording.times[i]),
            "state": {k: self.recording.columns[k][i].copy() for k in self._states},
        }

    def kinematic(self):
        """Restore measured channels only. Target-only entities keep their state."""
        for i in range(len(self.recording)):
            yield self.target.restore_measured(self._state(i))

    def resimulate(self):
        """Restore the initial state once, then advance using recorded controls."""
        if not self._actions or any(k.endswith("/ctrl") for k in self.unused):
            raise ValueError("Missing or unbound recorded controls")
        times = self.recording.times
        if len(times) < 2:
            raise ValueError("Need at least two frames")
        for dt in np.diff(times):
            ticks(dt, self.target.tick_s)
        if not callable(getattr(self.target, "step", None)):
            raise TypeError("Expected a simulation adapter with step()")
        self.target.restore_measured(self._state(0))
        rows = (
            {
                "time_s": float(t - times[0]),
                "action": {k: self.recording.columns[k][i] for k in self._actions},
            }
            for i, t in enumerate(times[:-1])
        )
        for _, result in playback(self.target, rows, end_s=float(times[-1] - times[0])):
            yield result
