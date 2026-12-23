"""Sources of training episodes other than an endless stream of new ones.

    StoredEpisodes  a fixed number of episodes, drawn from again and again
    Replay          new episodes mixed with recent ones that the model predicted badly

Both keep what frames are drawn from (positions, background codes, walls) and not the frames,
which are drawn again when an episode is used. That is as fast as sampling a new episode, and a
stored episode takes a few kilobytes instead of 200.
"""

from __future__ import annotations

import copy
from dataclasses import fields, replace

import torch

from .device import Rng
from .world import Batch, DotWorld

Tensor = torch.Tensor


def _apply(fn, *batches: Batch) -> Batch:
    """A batch whose every tensor is fn of the tensors in the same place of `batches`. Frames are
    left out."""
    out = {}
    for f in fields(Batch):
        values = [getattr(batch, f.name) for batch in batches]
        if f.name == "obs" or values[0] is None:
            out[f.name] = None
        elif isinstance(values[0], dict):
            out[f.name] = {name: fn(*(value[name] for value in values)) for name in values[0]}
        else:
            out[f.name] = fn(*values)
    return Batch(**out)


def _join(a: Batch, b: Batch) -> Batch:
    return _apply(lambda x, y: torch.cat([x, y]), a, b)


class StoredEpisodes:
    """`episodes` episodes of a world, sampled once. `sample` picks among them at random."""

    def __init__(self, world: DotWorld, episodes: int, seed: int, chunk: int = 1024):
        if episodes < 1:
            raise ValueError("a finite data set needs at least one episode")
        self.world, self.episodes = world, episodes
        self.rng = Rng(world.device, seed)
        self.stored: Batch | None = None
        for start in range(0, episodes, chunk):
            part = replace(world.sample(min(chunk, episodes - start)), obs=None)
            self.stored = part if self.stored is None else _join(self.stored, part)

    def shuffled(self, seed: int) -> StoredEpisodes:
        """The same episodes, drawn in an order of their own."""
        other = copy.copy(self)
        other.rng = Rng(self.world.device, seed)
        return other

    def sample(self, n: int) -> Batch:
        pick = (self.rng.rand(n) * self.episodes).long().clamp_max(self.episodes - 1)
        return self.world.redrawn(_apply(lambda x: x[pick], self.stored))


class Replay:
    """Batches in which a share of the episodes are old ones that surprised the model.

    The last `capacity` new episodes are kept, each with the model's error on it from the last
    time it was used (`feedback`). The replayed part of a batch is drawn at random from the
    `top` share of the kept episodes with the largest errors. Until the store is full, every
    episode is new.
    """

    def __init__(self, world: DotWorld | StoredEpisodes, share: float, capacity: int, top: float, seed: int):
        if not 0.0 < share < 1.0:
            raise ValueError("the replayed share of a batch must lie between 0 and 1")
        if capacity < 1 or not 0.0 < top <= 1.0:
            raise ValueError("replay needs a store of at least one episode and a top share between 0 and 1")
        self.source, self.share, self.capacity, self.top = world, share, capacity, top
        self.world = world.world if isinstance(world, StoredEpisodes) else world
        self.rng = Rng(self.world.device, seed)
        self.kept: Batch | None = None
        self.error: Tensor | None = None  # [episodes kept]
        self._oldest = 0  # the place that the next new episode takes once the store is full
        self._slots: Tensor | None = None  # where the episodes of the last batch are kept

    def sample(self, n: int) -> Batch:
        if n > self.capacity:
            raise ValueError("the replay store must hold at least one batch")
        full = self.kept is not None and self.error.shape[0] == self.capacity
        old = min(n - 1, round(n * self.share)) if full else 0
        batch = self.source.sample(n - old)
        fresh = self._keep(replace(batch, obs=None))
        if old == 0:
            self._slots = fresh
            return batch
        # Drawn after the new episodes moved in, but never from among them: their error is not
        # known yet, and what they replaced is gone.
        known = self.error.clone()
        known[fresh] = -float("inf")
        candidates = known.topk(max(1, min(round(self.capacity * self.top), self.capacity - (n - old)))).indices
        pick = candidates[(self.rng.rand(old) * candidates.shape[0]).long().clamp_max(candidates.shape[0] - 1)]
        self._slots = torch.cat([fresh, pick])
        replayed = self.world.redrawn(_apply(lambda x: x[pick], self.kept))
        both = _join(batch, replayed)
        return replace(both, obs=torch.cat([batch.obs, replayed.obs]))

    def _keep(self, new: Batch) -> Tensor:
        """Store new episodes, the oldest ones making room, and return their places."""
        n = next(iter(new.factors.values())).shape[0]
        have = 0 if self.error is None else self.error.shape[0]
        if have < self.capacity:
            n = min(n, self.capacity - have)  # the batch that fills the store may not fit in whole
            new, unknown = _apply(lambda x: x[:n], new), torch.zeros(n, device=self.world.device)
            self.kept = new if self.kept is None else _join(self.kept, new)
            self.error = unknown if self.error is None else torch.cat([self.error, unknown])
            return torch.arange(have, have + n, device=self.world.device)
        places = (self._oldest + torch.arange(n, device=self.world.device)) % self.capacity
        self._oldest = (self._oldest + n) % self.capacity

        def put(store: Tensor, value: Tensor) -> Tensor:
            store[places] = value
            return store

        self.kept = _apply(put, self.kept, new)
        return places

    def feedback(self, error: Tensor) -> None:
        """The model's error on each episode of the last batch, [n]."""
        self.error[self._slots] = error[: self._slots.shape[0]].float()
