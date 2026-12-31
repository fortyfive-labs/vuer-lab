"""Actor and critic networks independent of the optimization algorithm."""

from vuer_env.spaces import Discrete

from ._torch import torch
from .policy import action_width, observation_spaces, width

nn = torch.nn
Categorical = torch.distributions.Categorical
Independent = torch.distributions.Independent
Normal = torch.distributions.Normal


class RunningMoments(nn.Module):
    def __init__(self, size, epsilon=0.01, clip=10.0):
        super().__init__()
        self.register_buffer("count", torch.zeros(()))
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("variance", torch.ones(size))
        self.epsilon = epsilon
        self.clip = clip

    @torch.no_grad()
    def update(self, data):
        count = len(data)
        delta = data.mean(dim=0) - self.mean
        total = self.count + count
        self.variance.copy_(
            (
                self.variance * self.count
                + data.var(dim=0, unbiased=False) * count
                + delta.square() * self.count * count / total
            )
            / total
        )
        self.mean.add_(delta * count / total)
        self.count.copy_(total)

    def forward(self, data):
        scale = self.variance.clamp_min(0).sqrt() + self.epsilon
        normalized = ((data - self.mean) / scale).clamp(-self.clip, self.clip)
        return torch.where(self.count > 0, normalized, data)


def mlp(input_width, output_width, hidden_dims):
    modules = []
    for size in hidden_dims:
        modules.extend((nn.Linear(input_width, size), nn.ELU()))
        input_width = size
    modules.append(nn.Linear(input_width, output_width))
    return nn.Sequential(*modules)


class ActorCritic(nn.Module):
    def __init__(self, observation_space, action_space, config):
        super().__init__()
        actor_obs, critic_obs = observation_spaces(observation_space)
        actor_dim, critic_dim = width(actor_obs), width(critic_obs)
        self.action_dim = action_width(action_space)
        self.discrete = isinstance(action_space, Discrete)
        self.actor = mlp(actor_dim, self.action_dim, config.hidden_dims)
        self.critic = mlp(critic_dim, 1, config.hidden_dims)
        if not self.discrete:
            self.std = nn.Parameter(
                torch.full((self.action_dim,), config.init_noise_std)
            )
        self.actor_moments = (
            RunningMoments(actor_dim)
            if config.normalize_observations
            else nn.Identity()
        )
        self.critic_moments = (
            RunningMoments(critic_dim)
            if config.normalize_observations
            else nn.Identity()
        )

    def observations(self, actor, critic, *, update=False):
        if update and isinstance(self.actor_moments, RunningMoments):
            self.actor_moments.update(actor)
            self.critic_moments.update(critic)
        return self.actor_moments(actor), self.critic_moments(critic)

    def distribution_parameters(self, observation):
        output = self.actor(observation)
        if self.discrete:
            return output
        return torch.cat((output, self.std.clamp_min(1e-6).expand_as(output)), dim=-1)

    def distribution_from_parameters(self, parameters):
        if self.discrete:
            return Categorical(logits=parameters)
        location, scale = parameters.chunk(2, dim=-1)
        return Independent(Normal(location, scale), 1)

    def distribution(self, observation):
        return self.distribution_from_parameters(
            self.distribution_parameters(observation)
        )

    def value(self, observation):
        return self.critic(observation).squeeze(-1)

    @torch.no_grad()
    def constrain_std(self):
        if not self.discrete:
            self.std.clamp_(min=0.001)


# A network that was saved whole names this module, also in files of version 0.2.5.
for _network in (RunningMoments, ActorCritic):
    _network.__module__ = "vuer_lab.policy"
