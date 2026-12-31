"""What a policy sees and does, as plain arrays. The networks are in ``networks``."""

from math import prod

import numpy as np
from vuer_env.spaces import Box, Dict, Discrete


def flatten(space, value):
    if isinstance(space, Box):
        array = np.asarray(value, dtype=np.float32)
        if array.shape != space.shape:
            raise ValueError(
                f"Observation shape {array.shape} does not match {space.shape}"
            )
        return array.reshape(-1).copy()
    if isinstance(space, Discrete):
        if not space.contains(value):
            raise ValueError(f"Discrete observation {value!r} is outside its space")
        result = np.zeros(space.n, dtype=np.float32)
        result[int(value) - space.start] = 1
        return result
    if isinstance(space, Dict):
        return np.concatenate(
            [
                flatten(child, value[name])
                if name in value or space.required
                else np.zeros(width(child), dtype=np.float32)
                for name, child in space.items()
            ]
        )
    raise TypeError(f"Unsupported observation space {type(space).__name__}")


def width(space):
    if isinstance(space, Box):
        return prod(space.shape)
    if isinstance(space, Discrete):
        return space.n
    if isinstance(space, Dict):
        return sum(width(child) for child in space.values())
    raise TypeError(f"Unsupported space {type(space).__name__}")


def observation_spaces(space):
    if isinstance(space, Dict):
        actor_key = policy_observation_key(space)
        if actor_key is not None:
            return space[actor_key], space.spaces.get("critic", space[actor_key])
    return space, space


def policy_observation_key(space):
    if "actor" in space.spaces and "policy" in space.spaces:
        raise ValueError("Choose one policy observation group: actor or policy")
    if "actor" in space.spaces:
        return "actor"
    if "policy" in space.spaces:
        return "policy"
    if "critic" in space.spaces:
        raise ValueError(
            "A critic observation group requires a separate actor or policy group"
        )
    return None


def policy_observation(space, value):
    """The part of an observation that the policy may see: its actor or policy group.

    An environment without groups shows the policy its whole observation.
    """
    key = policy_observation_key(space) if isinstance(space, Dict) else None
    return value if key is None else value[key]


def observation_groups(space, value):
    actor_key = policy_observation_key(space) if isinstance(space, Dict) else None
    if actor_key is not None:
        critic_key = "critic" if "critic" in space.spaces else actor_key
        return flatten(space[actor_key], value[actor_key]), flatten(
            space[critic_key], value[critic_key]
        )
    vector = flatten(space, value)
    return vector, vector


def space_signature(space):
    if isinstance(space, Dict):
        return {
            "kind": "dict",
            "required": space.required,
            "items": [[key, space_signature(child)] for key, child in space.items()],
        }
    return space.describe()


def action_to_env(space, value):
    if isinstance(space, Discrete):
        return int(np.asarray(value).reshape(-1)[0]) + space.start
    if isinstance(space, Box):
        reshaped = np.asarray(value).reshape(space.shape)
        return np.clip(reshaped, space.low, space.high).astype(space.dtype)
    items, position = {}, 0
    for name, child in space.items():
        length = width(child)
        items[name] = action_to_env(child, value[position : position + length])
        position += length
    return items


def action_width(space):
    if isinstance(space, Discrete):
        return space.n
    if isinstance(space, Box):
        return width(space)
    if isinstance(space, Dict):
        if any(isinstance(child, Discrete) for child in space.values()):
            raise TypeError("Dictionary actions require continuous Box spaces")
        return sum(action_width(child) for child in space.values())
    raise TypeError(f"Unsupported action space {type(space).__name__}")


def __getattr__(name):
    # They were here once, and they need PyTorch, which only training installs.
    if name in ("ActorCritic", "RunningMoments", "mlp"):
        from . import networks

        return getattr(networks, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
