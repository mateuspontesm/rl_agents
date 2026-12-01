from collections import namedtuple

import gym
import gymnasium
import numpy as np
import torch


def get_space_type(space):
    """
    Name of the space type.
    Supported spaces: "Box", "Discrete", "MultiDiscrete", "MultiBinary"
    or "Tuple"
    Supported env frameworks: gym and gymnasium
    """
    if type(space) in [gym.spaces.MultiBinary, gymnasium.spaces.MultiBinary]:
        space_type = "MultiBinary"
    elif type(space) in [gym.spaces.Box, gymnasium.spaces.Box]:
        space_type = "Box"
    elif type(space) in [gym.spaces.Discrete, gymnasium.spaces.Discrete]:
        space_type = "Discrete"
    elif type(space) in [
        gym.spaces.MultiDiscrete,
        gymnasium.spaces.MultiDiscrete,
    ]:
        space_type = "MultiDiscrete"
    elif type(space) in [gym.spaces.Tuple, gymnasium.spaces.Tuple]:
        space_type = "Tuple"
    else:
        raise NotImplementedError(f"{type(space).__name__} spaces are not supported.")
    return space_type


def soft_update(model, target_model, tau):
    """Polyak update: target = (1 - tau) * target + tau * model."""
    with torch.no_grad():
        for target_param, param in zip(target_model.parameters(), model.parameters()):
            target_param.data.mul_(1 - tau)
            target_param.data.add_(tau * param.data)


def get_action_split(space):
    """
    Size of each categorical sub-space ([n] for Discrete and MultiBinary,
    nvec for MultiDiscrete), or None for Box.
    """
    space_type = get_space_type(space)
    if space_type in ["Discrete", "MultiBinary"]:
        action_split = [space.n]
    elif space_type == "MultiDiscrete":
        action_split = space.nvec.tolist()
    else:
        action_split = None
    return action_split


def standardize_value(vector):
    """Zero mean and unit std."""
    return (vector - vector.mean()) / (vector.std() + 1e-8)


def get_flat_dim(space):
    """Size of the flattened space (one-hot size for Discrete spaces)."""
    if isinstance(space, gym.spaces.Space):
        num_flat = gym.spaces.utils.flatdim(space)
    else:
        num_flat = gymnasium.spaces.utils.flatdim(space)
    return num_flat


def get_obs_shape(space):
    """
    Shape of an observation as stored in the buffers and passed to the models
    (without the batch dimension): the space's own shape, (1,) for scalar
    observations (e.g. Discrete). Observations are taken as the env returns
    them, without one-hot encoding or flattening.
    """
    shape = getattr(space, "shape", None)
    if shape is None:
        raise NotImplementedError(
            f"{type(space).__name__} observation spaces are not supported yet: "
            "observations must be arrays with a shape (e.g. Box)."
        )
    return tuple(int(d) for d in shape) or (1,)


def get_obs_dtype(space):
    """
    Storage dtype of the observations of space: the space's dtype if it is an
    integer or bool one (e.g. uint8 images, 4x smaller than float32), float32
    otherwise. They are cast to float when sampled.
    """
    dtype = getattr(space, "dtype", None)
    dtype = np.dtype(np.float32 if dtype is None else dtype)
    if np.issubdtype(dtype, np.integer) or dtype == np.bool_:
        return dtype
    return np.dtype(np.float32)


def is_image_space(space):
    """
    Whether space holds images, by SB3's rule: a 3-D uint8 Box with bounds
    0 and 255 (taken as (C, H, W)).
    """
    return (
        isinstance(space, (gym.spaces.Box, gymnasium.spaces.Box))
        and len(space.shape) == 3
        and space.dtype == np.uint8
        and np.all(space.low == 0)
        and np.all(space.high == 255)
    )


def format_obs(obs, space):
    """
    Observations of space, from a single env or a vector env (or any batch),
    as an array [batch, *get_obs_shape(space)] of get_obs_dtype(space): only
    the batch dimension is added for a single observation, the values are
    not transformed.
    """
    obs_shape = get_obs_shape(space)
    obs = np.asarray(obs, dtype=get_obs_dtype(space))
    try:
        return obs.reshape(-1, *obs_shape)
    except ValueError:
        raise ValueError(
            f"Received observation shape {obs.shape} does not match the network "
            f"input {obs_shape} (from the observation space {space})."
        ) from None


def get_action_dim(space, one_hot_action=True):
    """
    Size of a stored action: the flat size, with Discrete and MultiDiscrete
    parts one-hot (the format of the agents). one_hot_action=False gives the
    index count instead.
    """
    space_type = get_space_type(space)
    if space_type == "Box":
        num_dim = get_flat_dim(space)
    elif space_type == "Discrete" and not one_hot_action:
        num_dim = 1
    elif space_type == "Discrete" and one_hot_action:
        num_dim = get_flat_dim(space)
    elif space_type == "MultiDiscrete" and not one_hot_action:
        num_dim = len(space.nvec)
    elif space_type == "MultiDiscrete" and one_hot_action:
        num_dim = get_flat_dim(space)
    elif space_type == "MultiBinary":
        num_dim = get_flat_dim(space)
    else:
        num_dim = get_flat_dim(space)
    return num_dim


def get_one_hot_offsets(space, start=0):
    """
    Positions, in the flat action vector, of the first entry of each one-hot
    part (the Discrete and MultiDiscrete sub-spaces, also inside Tuple spaces).
    """
    space_type = get_space_type(space)
    if space_type == "Discrete":
        return [start]
    if space_type == "MultiDiscrete":
        nvec = np.asarray(space.nvec).reshape(-1)
        return (start + np.concatenate([[0], np.cumsum(nvec)[:-1]])).tolist()
    if space_type == "Tuple":
        offsets = []
        for sub_space in space.spaces:
            offsets += get_one_hot_offsets(sub_space, start)
            start += get_flat_dim(sub_space)
        return offsets
    return []


def numpy_categorical_from_ohe(arr, sizes):
    """Indices [..., n_sub_spaces] from concatenated one-hots (numpy)."""
    if len(sizes) == 1:
        out = np.expand_dims(np.argmax(arr, axis=-1), -1)
    else:
        # Split per sub-space on the last axis (works for batches):
        split_actions = np.split(
            arr, np.array([sum(sizes[:ii]) for ii in range(1, len(sizes))]), axis=-1
        )
        out = np.stack([np.argmax(a, -1) for a in split_actions], -1)
    return out


def torch_categorical_from_ohe(arr, sizes):
    """Indices [..., n_sub_spaces] from concatenated one-hots (torch)."""
    if len(sizes) == 1:
        out = torch.argmax(arr, -1).unsqueeze(-1)
    else:
        # Split per sub-space on the last axis (works for batches):
        split_actions = torch.split(arr, sizes, dim=-1)
        out = torch.stack([torch.argmax(a, -1) for a in split_actions], -1)
    return out


def get_categorical_from_one_hot(arr, sizes):
    """Indices from concatenated one-hots, for numpy arrays or torch tensors."""
    if isinstance(arr, np.ndarray):
        out = numpy_categorical_from_ohe(arr, sizes)
    elif isinstance(arr, torch.Tensor):
        out = torch_categorical_from_ohe(arr, sizes)
    else:
        raise TypeError("input is not a numpy array or a torch tensor")

    return out


def get_one_hot_from_categorical(arr, sizes):
    """Concatenated one-hots from indices [..., n_sub_spaces] (torch)."""
    if arr.shape[-1] == 1:
        arr = arr.squeeze(-1)
    if len(sizes) == 1:
        out = torch.nn.functional.one_hot(arr, sizes[0])
    else:
        ohe = [
            torch.nn.functional.one_hot(arr[..., ii], sizes[ii])
            for ii in range(len(sizes))
        ]
        out = torch.concat(ohe, -1)
    return out


def to_batch(x, shape, rec=False, device="cpu"):
    """
    Converts an input from a single env [*shape] or a vector env
    [num_envs, *shape] into a float tensor [batch, *shape], or
    [batch, 1, *shape] for recurrent models (batch_first). shape is the shape
    of one input (an int for vectors), e.g. get_obs_shape(observation_space)
    for observations formatted by format_obs.
    """
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    x = torch.as_tensor(x, dtype=torch.float32, device=device).reshape(-1, *shape)
    return x.unsqueeze(1) if rec else x


def to_numpy_action(action, is_vector_env):
    """
    Converts a batched action tensor [batch, (1,) action_dim] into a numpy
    array: [num_envs, action_dim] for vector envs (or batched inputs), or
    [action_dim] for a single env. The values are not changed (see
    action_to_env for the env format).
    """
    action = action.reshape(action.shape[0], -1).cpu().numpy()
    if is_vector_env or action.shape[0] > 1:
        return action
    return action[0]


def action_to_env(action, action_space):
    """
    Converts actions in the format of the agents (and buffers):
    a flat vector [action_dim] for a single env or [num_envs, action_dim] for a vector env, into the format of the env, per part of action_space:
    - Discrete: the index (argmax, so relaxed one-hots work too);
    - MultiDiscrete: the index of each sub-space (argmax per sub-space);
    - MultiBinary: 0 or 1 (threshold at 0.5);
    - Box: the values clipped to the bounds, in the space's shape;
    - Tuple: a tuple with each part converted.
    Vector envs get one entry per env (num_envs first).
    """
    action = np.asarray(action)
    lead = action.shape[:-1]  # () for a single env, (num_envs,) for a vector env
    space_type = get_space_type(action_space)
    if space_type == "Discrete":
        index = action.argmax(-1) + int(getattr(action_space, "start", 0))
        return int(index) if not lead else index.astype(np.int64)
    if space_type == "MultiDiscrete":
        nvec = np.asarray(action_space.nvec).reshape(-1)
        parts = np.split(action, np.cumsum(nvec)[:-1], axis=-1)
        index = np.stack([p.argmax(-1) for p in parts], -1)
        index = index + np.asarray(getattr(action_space, "start", 0)).reshape(-1)
        return index.reshape(*lead, *action_space.shape).astype(action_space.dtype)
    if space_type == "MultiBinary":
        binary = (action >= 0.5).reshape(*lead, *action_space.shape)
        return binary.astype(action_space.dtype)
    if space_type == "Box":
        values = action.reshape(*lead, *action_space.shape)
        values = np.clip(values, action_space.low, action_space.high)
        return values.astype(action_space.dtype)
    # Tuple: the parts are concatenated in order:
    sizes = [get_flat_dim(space) for space in action_space.spaces]
    parts = np.split(action, np.cumsum(sizes)[:-1], axis=-1)
    return tuple(action_to_env(p, s) for p, s in zip(parts, action_space.spaces))


def perturb_action(action, action_space, noise_fn):
    """
    Action tensor [..., action_dim] in the format of the agents with noise,
    kept valid for each part of action_space. noise_fn takes a tensor and
    returns noise of its shape (e.g. clipped Gaussian noise):
    - Box: noise added to the values, clipped to the bounds;
    - Discrete, MultiDiscrete: noise added to the log probabilities of each
      sub-space, then a softmax per sub-space (for relaxed one-hot actions
      softmax(logits), the same as noise on the logits);
    - MultiBinary: noise added to the logits log(p) - log(1 - p), then a
      sigmoid (the same as noise on the logits of relaxed Bernoulli actions);
    - Tuple: each part as its space.
    Used by TD3 for target policy smoothing.
    """
    space_type = get_space_type(action_space)
    if space_type == "Box":
        low = torch.as_tensor(
            np.asarray(action_space.low).reshape(-1), device=action.device
        )
        high = torch.as_tensor(
            np.asarray(action_space.high).reshape(-1), device=action.device
        )
        return torch.clip(action + noise_fn(action), low, high)
    if space_type in ("Discrete", "MultiDiscrete"):
        log_probs = action.clamp_min(torch.finfo(action.dtype).tiny).log()
        noisy = log_probs + noise_fn(log_probs)
        sizes = get_action_split(action_space)
        parts = torch.split(noisy, sizes, dim=-1)
        return torch.cat([torch.softmax(p, dim=-1) for p in parts], dim=-1)
    if space_type == "MultiBinary":
        logits = torch.log(action) - torch.log1p(-action)
        return torch.sigmoid(logits + noise_fn(logits))
    # Tuple: the parts are concatenated in order:
    sizes = [get_flat_dim(space) for space in action_space.spaces]
    parts = torch.split(action, sizes, dim=-1)
    return torch.cat(
        [perturb_action(p, s, noise_fn) for p, s in zip(parts, action_space.spaces)],
        dim=-1,
    )


def default_target_entropy(action_space, factor=0.2):
    """
    Target entropy of SAC's automatic temperature for an action space: -dim
    for Box (as in the SAC paper), and factor times the maximum entropy for
    the discrete spaces (relaxed actors): log(n) per Discrete or MultiDiscrete
    part, log(2) per MultiBinary entry.
    """
    space_type = get_space_type(action_space)
    if space_type == "Box":
        return -float(get_flat_dim(action_space))
    if space_type == "Discrete":
        return factor * float(np.log(action_space.n))
    if space_type == "MultiDiscrete":
        return factor * float(np.sum(np.log(action_space.nvec)))
    if space_type == "MultiBinary":
        return factor * get_flat_dim(action_space) * float(np.log(2.0))
    raise NotImplementedError(
        f"No default target entropy for {space_type} action spaces: pass target_entropy."
    )
