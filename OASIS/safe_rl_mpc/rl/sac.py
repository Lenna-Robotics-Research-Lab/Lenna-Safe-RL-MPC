"""Compact PyTorch Soft Actor-Critic implementation for 2-D waypoints."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..config import SACConfig


def mlp(sizes):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, observation_size, action_size, hidden_sizes):
        super().__init__()
        self.trunk_relu2 = mlp([observation_size, *hidden_sizes])
        self.trunk_relu2.add_module("last_relu", nn.ReLU())
        self.mean = nn.Linear(hidden_sizes[-1], action_size)
        self.log_std = nn.Linear(hidden_sizes[-1], action_size)

    def forward(self, observation):
        features = self.trunk_relu2(observation)
        return self.mean(features), torch.clamp(self.log_std(features), -5.0, 2.0)

    def sample(self, observation):
        mean, log_std = self(observation)
        distribution = torch.distributions.Normal(mean, log_std.exp())
        raw = distribution.rsample()
        action = torch.tanh(raw)
        log_probability = distribution.log_prob(raw) - torch.log(1.0 - action.pow(2) + 1.0e-6)
        return action, log_probability.sum(-1, keepdim=True)


class Critic(nn.Module):
    def __init__(self, observation_size, action_size, hidden_sizes):
        super().__init__()
        input_size = observation_size + action_size
        self.q1 = mlp([input_size, *hidden_sizes, 1])
        self.q2 = mlp([input_size, *hidden_sizes, 1])

    def forward(self, observation, action):
        value = torch.cat([observation, action], -1)
        return self.q1(value), self.q2(value)


class SACAgent:
    def __init__(self, observation_size, action_size, config: SACConfig, device="auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.config = config
        self.observation_size = observation_size
        self.action_size = action_size
        hidden = tuple(config.hidden_sizes)
        self.actor = Actor(observation_size, action_size, hidden).to(self.device)
        self.critic = Critic(observation_size, action_size, hidden).to(self.device)
        self.target_critic = deepcopy(self.critic).to(self.device)
        for parameter in self.target_critic.parameters():
            parameter.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.critic_learning_rate)
        self.log_alpha = torch.tensor(0.0, device=self.device, requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.alpha_learning_rate)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def act(self, observation, deterministic=False):
        tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                mean, _ = self.actor(tensor)
                action = torch.tanh(mean)
            else:
                action, _ = self.actor.sample(tensor)
        return action.cpu().numpy()[0].astype(np.float32)

    def update(self, replay, batch_size, demonstrations=None, imitation_weight=0.0):
        batch = {
            key: torch.as_tensor(value, dtype=torch.float32, device=self.device)
            for key, value in replay.sample(batch_size).items()
        }
        with torch.no_grad():
            next_action, next_log_probability = self.actor.sample(batch["next_observations"])
            tq1, tq2 = self.target_critic(batch["next_observations"], next_action)
            target_q = torch.minimum(tq1, tq2) - self.alpha.detach() * next_log_probability
            target = (
                self.config.reward_scale * batch["rewards"]
                + self.config.discount * (1.0 - batch["dones"]) * target_q
            )
        q1, q2 = self.critic(batch["observations"], batch["actions"])
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        sampled_action, log_probability = self.actor.sample(batch["observations"])
        aq1, aq2 = self.critic(batch["observations"], sampled_action)
        actor_loss = (self.alpha.detach() * log_probability - torch.minimum(aq1, aq2)).mean()
        imitation_loss = torch.zeros((), device=self.device)
        if demonstrations is not None and len(demonstrations[0]) and imitation_weight > 0.0:
            obs_array, act_array = demonstrations
            count = min(batch_size, len(obs_array))
            indices = np.random.randint(0, len(obs_array), size=count)
            demo_obs = torch.as_tensor(obs_array[indices], dtype=torch.float32, device=self.device)
            demo_actions = torch.as_tensor(act_array[indices], dtype=torch.float32, device=self.device)
            mean, _ = self.actor(demo_obs)
            imitation_loss = F.mse_loss(torch.tanh(mean), demo_actions)
            actor_loss = actor_loss + imitation_weight * imitation_loss
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        alpha_loss = -(self.log_alpha * (log_probability.detach() + self.config.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()
        tau = self.config.target_smoothing
        with torch.no_grad():
            for target_parameter, parameter in zip(
                self.target_critic.parameters(), self.critic.parameters()
            ):
                target_parameter.mul_(1.0 - tau).add_(parameter, alpha=tau)
        return {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "alpha": float(self.alpha.item()),
            "imitation_loss": float(imitation_loss.item()),
        }

    def behavior_clone(self, observations, actions, steps, batch_size=128, seed=0):
        rng = np.random.default_rng(seed)
        loss_value = 0.0
        for _ in range(steps):
            indices = rng.integers(0, len(observations), size=min(batch_size, len(observations)))
            obs = torch.as_tensor(observations[indices], dtype=torch.float32, device=self.device)
            targets = torch.as_tensor(actions[indices], dtype=torch.float32, device=self.device)
            mean, _ = self.actor(obs)
            loss = F.mse_loss(torch.tanh(mean), targets)
            self.actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.actor_optimizer.step()
            loss_value = float(loss.item())
        return loss_value

    def save(self, path, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "observation_format": ("padded_obstacles_action_history5_v1"
                    if (self.observation_size - 4) % 7 == 5 else "padded_obstacles_v1"),
                "actor_final_relu": isinstance(self.actor.trunk_relu2.last_relu, nn.ReLU),
                "observation_size": self.observation_size,
                "action_size": self.action_size,
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "target_critic": self.target_critic.state_dict(),
                "log_alpha": float(self.log_alpha.detach().cpu()),
                "metadata": metadata or {},
            },
            path,
        )

    def load(self, path):
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(path, map_location=self.device)
        if checkpoint.get("observation_format") not in ("padded_obstacles_v1", "padded_obstacles_action_history5_v1"):
            raise ValueError(
                "This checkpoint uses an older or unknown observation "
                "format. Train a new checkpoint for padded obstacle slots."
            )        
        if checkpoint["observation_size"] != self.observation_size:
            raise ValueError("checkpoint observation size mismatch")
        actor_state = checkpoint["actor"]
        legacy_actor = any(key.startswith("trunk.") for key in actor_state)
        final_relu = checkpoint.get("actor_final_relu", not legacy_actor)
        self.actor.trunk_relu2.last_relu = nn.ReLU() if final_relu else nn.Identity()
        if legacy_actor:
            actor_state = {key.replace("trunk.", "trunk_relu2.", 1): value
                           for key, value in actor_state.items()}
        self.actor.load_state_dict(actor_state)
        self.critic.load_state_dict(checkpoint["critic"])
        self.target_critic.load_state_dict(checkpoint["target_critic"])
        self.log_alpha.data.fill_(checkpoint.get("log_alpha", 0.0))
        return checkpoint.get("metadata", {})
