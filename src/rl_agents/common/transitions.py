from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import numpy as np
    import torch

# ########################### FILE HEADER ########################## #
# The two transition formats of the buffers, built by name only:
# 1. Step: one env step (one entry per env for vector envs), as given to the
#    n-step handler of the replay buffers.
# 2. Batch: what every buffer's sample returns. Fields a buffer does not
#    produce are None.
# 3. concat_batches: the rows of several batches in one (e.g. real and model
#    transitions, see MBPO).
# 4. SequenceBatch: what SequenceReplayBuffer samples (Dreamer's format).
# ################################################################## #


@dataclass
class Step:
    """One env step (one entry per env for vector envs)."""

    observation: np.ndarray
    action: Any
    reward: Any
    next_observation: np.ndarray
    done: Any
    terminal: Any
    action_mask: Any
    t: Any = None  # the step's index in its episode (optional)


@dataclass
class Batch:
    """
    Batch sampled from a buffer: [batch, dim] tensors, or
    [batch, seq_len, dim] for the recurrent buffers. Fields the buffer does
    not produce are None:
    - on-policy buffers: values, next_values, returns and advantages;
    - replay buffers: gammas (discount of the n-step bootstrap) and weights
      (importance sampling weights, ones without prioritization);
    - recurrent buffers: h_actor and h_critic, the hidden states at the start
      of each sequence ([1, batch, hidden], or [hx, cx] for LSTM);
    - replay buffers, when t is pushed: t, the step's index in its episode
      (of the first step of an n-step transition).
    """

    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: Optional[torch.Tensor] = None
    dones: Optional[torch.Tensor] = None
    terminals: Optional[torch.Tensor] = None
    action_masks: Optional[torch.Tensor] = None
    traj_masks: Optional[torch.Tensor] = None
    values: Optional[torch.Tensor] = None
    next_values: Optional[torch.Tensor] = None
    returns: Optional[torch.Tensor] = None
    advantages: Optional[torch.Tensor] = None
    gammas: Optional[torch.Tensor] = None
    weights: Optional[torch.Tensor] = None
    h_actor: Any = None
    h_critic: Any = None
    t: Optional[torch.Tensor] = None


# Names of the Batch fields:
BATCH_FIELDS = tuple(f.name for f in fields(Batch))


def concat_batches(batches):
    """
    One batch with the rows of batches (concatenated on the first dimension,
    [batch, dim] batches), of their type: a Batch, or a subclass with more
    fields (e.g. MultiAgentBatch, whose critic observations are concatenated
    too). The batches must be of the same type. A field must be in every
    batch or in none (set it to None in the others to drop it); recurrent
    batches (h_actor, h_critic) are not concatenated.
    """
    import torch

    batch_type = type(batches[0])
    if any(type(batch) is not batch_type for batch in batches):
        raise ValueError(
            "concat_batches takes batches of one type, not "
            f"{sorted({type(b).__name__ for b in batches})}."
        )
    values = {}
    for name in (f.name for f in fields(batch_type)):
        parts = [getattr(batch, name) for batch in batches]
        if all(part is None for part in parts):
            values[name] = None
            continue
        if any(part is None for part in parts):
            raise ValueError(
                f"{name} is in some of the batches only: set it to None to drop it."
            )
        if name in ("h_actor", "h_critic"):
            raise ValueError("Batches with hidden states are not concatenated.")
        values[name] = torch.cat(parts, dim=0)
    return batch_type(**values)


@dataclass
class SequenceBatch:
    """
    Chunks of consecutive steps, as SequenceReplayBuffer samples them (the
    format of Dreamer's world model), all [batch, length, ...] tensors:
    - observations: obs_t;
    - actions: the action a_{t-1} that led to obs_t (zeros where is_first);
    - rewards: its reward r_{t-1} ([batch, length, 1], zero where is_first);
    - is_first: 1 where a latent state starts from zero: the first step of an
      episode and the first step of every chunk;
    - is_terminal: 1 where obs_t is terminal (the task ended; a truncation
      only shows as the next row's is_first).
    """

    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    is_first: torch.Tensor
    is_terminal: torch.Tensor
