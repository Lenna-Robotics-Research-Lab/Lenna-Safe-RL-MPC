"""PyTorch Soft Actor-Critic for continuous 2-D subgoal actions."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..config import SACConfig
from .replay_buffer import ReplayBuffer


LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


def _mlp(sizes: Iterable[int], output_activation: nn.Module | None = None) -> nn.Sequential:
    sizes = list(sizes)
    layers = []
    for index in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[index], sizes[index + 1]))
        if index < len(sizes) - 2:
            layers.append(nn.ReLU())
        elif output_activation is not None:
            layers.append(output_activation)
    return nn.Sequential(*layers)


class GaussianActor(nn.Module):
    def __init__(self, observation_size: int, action_size: int, hidden_sizes: Tuple[int, int]) -> None:
        super().__init__()
        self.trunk = _mlp([observation_size, *hidden_sizes])
        self.mean = nn.Linear(hidden_sizes[-1], action_size)
        self.log_std = nn.Linear(hidden_sizes[-1], action_size)

    def forward(self, observation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.trunk(observation)
        return self.mean(features), torch.clamp(self.log_std(features), LOG_STD_MIN, LOG_STD_MAX)

    def sample(self, observation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self(observation)
        distribution = torch.distributions.Normal(mean, log_std.exp())
        raw_action = distribution.rsample()
        action = torch.tanh(raw_action)
        log_probability = distribution.log_prob(raw_action)
        log_probability -= torch.log(1.0 - action.pow(2) + 1.0e-6)
        return action, log_probability.sum(dim=-1, keepdim=True)


class TwinCritic(nn.Module):
    def __init__(self, observation_size: int, action_size: int, hidden_sizes: Tuple[int, int]) -> None:
        super().__init__()
        input_size = observation_size + action_size
        self.q1 = _mlp([input_size, *hidden_sizes, 1])
        self.q2 = _mlp([input_size, *hidden_sizes, 1])

    def forward(self, observation: torch.Tensor, action: torch.Tensor):
        features = torch.cat([observation, action], dim=-1)
        return self.q1(features), self.q2(features)


class SACAgent:
    def __init__(
        self,
        observation_size: int,
        action_size: int,
        config: SACConfig,
        device: str = "auto",
    ) -> None:
        self.observation_size = observation_size
        self.action_size = action_size
        self.config = config
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        hidden_sizes = tuple(config.hidden_sizes)
        self.actor = GaussianActor(observation_size, action_size, hidden_sizes).to(self.device)
        self.critic = TwinCritic(observation_size, action_size, hidden_sizes).to(self.device)
        self.target_critic = deepcopy(self.critic).to(self.device)
        for parameter in self.target_critic.parameters():
            parameter.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_learning_rate
        )
        self.log_alpha = torch.tensor(0.0, device=self.device, requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.alpha_learning_rate)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                mean, _ = self.actor(tensor)
                action = torch.tanh(mean)
            else:
                action, _ = self.actor.sample(tensor)
        return action.cpu().numpy()[0].astype(np.float32)

    def update(
        self,
        replay: ReplayBuffer,
        batch_size: int,
        demonstration_observations: np.ndarray | None = None,
        demonstration_actions: np.ndarray | None = None,
        imitation_weight: float = 0.0,
    ) -> Dict[str, float]:
        batch = {
            key: torch.as_tensor(value, dtype=torch.float32, device=self.device)
            for key, value in replay.sample(batch_size).items()
        }
        with torch.no_grad():
            next_actions, next_log_prob = self.actor.sample(batch["next_observations"])
            target_q1, target_q2 = self.target_critic(batch["next_observations"], next_actions)
            target_q = torch.minimum(target_q1, target_q2) - self.alpha.detach() * next_log_prob
            target = (
                self.config.reward_scale * batch["rewards"]
                + self.config.discount * (1.0 - batch["dones"]) * target_q
            )

        q1, q2 = self.critic(batch["observations"], batch["actions"])
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        actions, log_prob = self.actor.sample(batch["observations"])
        actor_q1, actor_q2 = self.critic(batch["observations"], actions)
        actor_loss = (self.alpha.detach() * log_prob - torch.minimum(actor_q1, actor_q2)).mean()
        imitation_loss = torch.zeros((), device=self.device)
        if (
            imitation_weight > 0.0
            and demonstration_observations is not None
            and demonstration_actions is not None
            and len(demonstration_observations) > 0
        ):
            demo_count = min(batch_size, len(demonstration_observations))
            indices = torch.randint(
                len(demonstration_observations), (demo_count,), device=self.device
            )
            demo_observations = torch.as_tensor(
                demonstration_observations, dtype=torch.float32, device=self.device
            )[indices]
            demo_actions = torch.as_tensor(
                demonstration_actions, dtype=torch.float32, device=self.device
            )[indices]
            demo_mean, _ = self.actor(demo_observations)
            imitation_loss = F.mse_loss(torch.tanh(demo_mean), demo_actions)
            actor_loss = actor_loss + imitation_weight * imitation_loss
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        alpha_loss = -(
            self.log_alpha * (log_prob.detach() + self.config.target_entropy)
        ).mean()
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

    def behavior_clone(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        steps: int,
        batch_size: int = 256,
        seed: int = 0,
    ) -> float:
        """Warm-start the actor from safe heuristic subgoal demonstrations."""

        rng = np.random.default_rng(seed)
        final_loss = 0.0
        for _ in range(steps):
            indices = rng.integers(0, len(observations), size=min(batch_size, len(observations)))
            obs = torch.as_tensor(observations[indices], dtype=torch.float32, device=self.device)
            target = torch.as_tensor(actions[indices], dtype=torch.float32, device=self.device)
            mean, _ = self.actor(obs)
            loss = F.mse_loss(torch.tanh(mean), target)
            self.actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.actor_optimizer.step()
            final_loss = float(loss.item())
        return final_loss

    def save(self, path: str | Path, metadata: Dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "observation_size": self.observation_size,
                "action_size": self.action_size,
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "target_critic": self.target_critic.state_dict(),
                "log_alpha": float(self.log_alpha.detach().cpu().item()),
                "metadata": metadata or {},
            },
            path,
        )

    def load(self, path: str | Path) -> Dict:
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(path, map_location=self.device)
        if checkpoint["observation_size"] != self.observation_size:
            raise ValueError("Checkpoint observation size does not match this environment.")
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.target_critic.load_state_dict(checkpoint["target_critic"])
        self.log_alpha.data.fill_(float(checkpoint.get("log_alpha", 0.0)))
        return checkpoint.get("metadata", {})
