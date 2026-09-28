"""Episode-boundary checkpoints for resumable SAC training."""

import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch


ARRAY_NAMES = (
    "observations",
    "next_observations",
    "actions",
    "rewards",
    "dones",
)

MODEL_NAMES = ("actor", "critic", "target_critic")
OPTIMIZER_NAMES = (
    "actor_optimizer",
    "critic_optimizer",
    "alpha_optimizer",
)


def save_training_checkpoint(path, agent, replay, signature, progress):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "format": "sac_training_v1",
        "signature": signature,
        "device_type": agent.device.type,
        "observation_size": agent.observation_size,
        "action_size": agent.action_size,
        "models": {
            name: getattr(agent, name).state_dict()
            for name in MODEL_NAMES
        },
        "optimizers": {
            name: getattr(agent, name).state_dict()
            for name in OPTIMIZER_NAMES
        },
        "log_alpha": agent.log_alpha.detach().cpu().clone(),
        "replay": {
            "capacity": replay.capacity,
            "size": replay.size,
            "position": replay.position,
            # Save populated entries only, not uninitialized memory.
            "arrays": {
                name: getattr(replay, name)[:replay.size].copy()
                for name in ARRAY_NAMES
            },
            "rng": replay.rng.bit_generator.state,
        },
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": (
                torch.cuda.get_rng_state_all()
                if agent.device.type == "cuda"
                else None
            ),
        },
        "progress": progress,
    }

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())

        # Same-directory replacement preserves the previous checkpoint
        # until the new file has been fully written.
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_training_checkpoint(path, agent, replay, signature):
    # Load only checkpoints created by your own trusted training runs.
    payload = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if payload.get("format") != "sac_training_v1":
        raise ValueError("Not a resumable SAC training checkpoint")
    if payload["signature"] != signature:
        raise ValueError(
            "Training settings differ from the saved run. "
            "Keep the config, seeds, CBF/feedback settings, "
            "demonstration count, and total episode target unchanged."
        )
    if payload["device_type"] != agent.device.type:
        raise ValueError("Resume on the same device type: CPU or CUDA")
    if (
        payload["observation_size"] != agent.observation_size
        or payload["action_size"] != agent.action_size
    ):
        raise ValueError("Checkpoint network dimensions differ")

    saved_replay = payload["replay"]
    if saved_replay["capacity"] != replay.capacity:
        raise ValueError("Checkpoint replay capacity differs")

    cuda_rng = payload["rng"]["cuda"]
    if cuda_rng is not None:
        if len(cuda_rng) != torch.cuda.device_count():
            raise ValueError("Visible CUDA device count differs")

    for name in MODEL_NAMES:
        getattr(agent, name).load_state_dict(payload["models"][name])

    with torch.no_grad():
        agent.log_alpha.copy_(
            payload["log_alpha"].to(agent.device)
        )

    for name in OPTIMIZER_NAMES:
        getattr(agent, name).load_state_dict(
            payload["optimizers"][name]
        )

    replay.size = int(saved_replay["size"])
    replay.position = int(saved_replay["position"])

    for name in ARRAY_NAMES:
        getattr(replay, name)[:replay.size] = (
            saved_replay["arrays"][name]
        )
    replay.rng.bit_generator.state = saved_replay["rng"]

    # Restore randomness after model/optimizer construction and loading.
    random.setstate(payload["rng"]["python"])
    np.random.set_state(payload["rng"]["numpy"])
    torch.set_rng_state(payload["rng"]["torch"])

    if cuda_rng is not None:
        torch.cuda.set_rng_state_all(cuda_rng)

    return payload["progress"]