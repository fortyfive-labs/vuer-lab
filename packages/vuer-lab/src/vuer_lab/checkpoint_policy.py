"""The policy file for a ``policy.pt``: it runs in the policy's own process. See ``checkpoint``."""

from types import SimpleNamespace

from vuer_env.spaces import Box, Dict, from_description

from vuer_lab._torch import torch
from vuer_lab.networks import ActorCritic
from vuer_lab.policy import action_to_env, flatten, observation_spaces


class Policy:
    """Always takes the most likely action, like the evaluation at the end of training."""

    def __init__(self, checkpoint):
        torch.set_num_threads(1)  # the network is small, and the answer stays the same
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        seen, self.actions = (
            _space(state[key]) for key in ("observation_space", "action_space")
        )
        self.seen, _ = observation_spaces(seen)
        shape = SimpleNamespace(
            hidden_dims=state["hidden_dims"],
            normalize_observations=state["normalize_observations"],
            init_noise_std=1.0,  # the file has its own
        )
        self.network = ActorCritic(seen, self.actions, shape)
        self.network.load_state_dict(state["policy"])

    @torch.inference_mode()
    def __call__(self, observation):
        seen = torch.from_numpy(flatten(self.seen, observation))
        actions = self.network.distribution(self.network.actor_moments(seen))
        return action_to_env(self.actions, actions.mode.numpy())


def _space(about):
    """The space that ``space_signature`` described."""
    if about["kind"] == "dict":
        spaces = {name: _space(item) for name, item in about["items"]}
        return Dict(spaces, required=about["required"])
    try:
        return from_description(about)
    except ValueError:  # from a robot's package, which is not imported here
        return Box.from_description(about)
