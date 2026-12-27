"""Capture a MuJoCo JointSpace rollout while the bundle owns scoring and reset."""

from pathlib import Path

import numpy as np

from .bundles import open_task, task_env, task_name
from .episodes import run_seed
from .policy_process import PolicyProcess
from .record import Recorder
from .runs import _describe
from .signals import recording_signals


class Measured:
    """Observe state immediately before each command, plus a final measurement."""

    def __init__(self, env, robot):
        import mujoco as mj
        from vuer_env.spaces import JointSpace

        space = env.action_space
        self.unwrapped = getattr(env, "unwrapped", env)
        if not isinstance(space, JointSpace) or space.quantity != "position":
            raise ValueError("Recording requires a joint position action space")
        self.env = env
        self.scene = self.unwrapped.scene
        if not hasattr(self.scene, "model") or not hasattr(self.scene, "data"):
            raise ValueError("Expected a MuJoCo task scene")
        model = self.scene.model
        if not robot or any(k in robot for k in "/. "):
            raise ValueError("Expected a single robot name")
        self.base = f"/robots/{robot}"
        self.joints = []
        self.free = []
        self.bindings = {}
        self.robot = robot
        self.units = {}
        for i in range(model.njnt):
            joint = model.joint(i)
            name = joint.name
            if mj.mjtJoint(int(joint.type[0])) == mj.mjtJoint.mjJNT_FREE:
                body = model.body(model.jnt_bodyid[i]).name
                if not body:
                    raise ValueError("Free bodies need names")
                self.free.append((body, i))
            elif name and mj.mjtJoint(int(joint.type[0])) in (
                mj.mjtJoint.mjJNT_HINGE,
                mj.mjtJoint.mjJNT_SLIDE,
            ):
                self.joints.append(name)
                self.units[name] = (
                    "rad" if mj.mjtJoint(int(joint.type[0])) == mj.mjtJoint.mjJNT_HINGE else "m"
                )
            else:
                raise ValueError("Expected named scalar robot joints and free objects")
        if not self.joints or not set(space.names) <= self.units.keys():
            raise ValueError("Action names must identify model joints")
        for role, names, suffix in (
            ("target", space.names, "/ctrl"),
            ("measured", self.joints, "/joints"),
        ):
            for i, name in enumerate(names):
                self.bindings[f"robots.{robot}.joints.{name}.position.{role}"] = {
                    "column": self.base + suffix,
                    "index": i,
                    "width": len(names),
                    "unit": self.units[name],
                }
        for name, _ in self.free:
            self.bindings[f"entities.{name}.pose.measured"] = {
                "column": f"/entities/{name}/pose",
                "frame": "world",
                "width": 7,
                "components": ["x", "y", "z", "qx", "qy", "qz", "qw"],
                "units": ["m"] * 3 + ["1"] * 4,
            }
        self.writer = Recorder()

    def __getattr__(self, key):
        return getattr(self.env, key)

    def capture(self, action):
        data = self.scene.data
        state = {
            self.base + "/joints": [data.joint(n).qpos[0] for n in self.joints],
            self.base + "/ctrl": action,
        }
        for name, i in self.free:
            state[f"/entities/{name}/pose"] = data.joint(i).qpos[[0, 1, 2, 4, 5, 6, 3]]
        self.writer.add(state, data.time)

    def step(self, action):
        self.last = np.array(action, copy=True)
        self.capture(self.last)
        return self.env.step(action)

    def finish(self):
        self.capture(self.last)
        demo = self.writer.recording()
        demo.metadata.update(
            signals=recording_signals(demo.columns, self.bindings),
            joint_order={self.robot: self.joints},
            quaternion="xyzw",
            capture="state",
        )
        return demo


def run_task(root, task, policy, seed, index, robot):
    import mujoco
    from importlib.metadata import version

    with open_task(root, task) as env:
        measured = Measured(env, robot)
        policy = PolicyProcess(Path(policy))
        report = run_seed(
            measured, policy, seed, measured.unwrapped.cfg.scene.episode_steps
        )
        if report.get("error"):
            raise ValueError(report["error"])
        demo = measured.finish()
        name = task_name(root, measured.unwrapped.task_id)
        demo.metadata.update(_describe(env, policy))
        demo.metadata.update(
            task=name,
            env=task_env(root, name),
            seed=seed,
            bundle=index["rootHash"],
            mujoco=mujoco.__version__,
            vuer_lab=version("vuer-lab"),
        )
        return demo, {
            k: report[k] for k in ("length", "success", "terminated", "truncated")
        }
