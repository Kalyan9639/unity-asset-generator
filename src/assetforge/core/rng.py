"""Standalone deterministic PCG32 PRNG with hash-keyed named sub-streams.

Implements canonical PCG-XSH-RR-64/32 without depending on NumPy's RNG streams,
so outputs stay byte-identical across Python/NumPy upgrades and future Rust ports.
"""

from __future__ import annotations

import math
from typing import Sequence, TypeVar

import xxhash

T = TypeVar("T")

_MASK64 = 0xFFFFFFFFFFFFFFFF
_MASK32 = 0xFFFFFFFF
_MULT = 6364136223846793005


class PCG32:
    """PCG32 random number generator with deterministic named sub-stream forking."""

    def __init__(self, seed: int = 42, stream: int = 54) -> None:
        self._root_seed = int(seed) & _MASK64
        self._state = 0
        self._inc = ((int(stream) << 1) | 1) & _MASK64
        self.next_u32()
        self._state = (self._state + self._root_seed) & _MASK64
        self.next_u32()

    @classmethod
    def from_key(cls, seed: int, *keys: str | int) -> PCG32:
        """Derive an independent PCG32 stream from a base seed and semantic key path."""
        h = xxhash.xxh64(seed=int(seed) & _MASK64)
        for k in keys:
            h.update(b"/")
            h.update(str(k).encode("utf-8"))
        digest = h.intdigest()
        stream = xxhash.xxh64_intdigest(b"stream:" + "/".join(map(str, keys)).encode("utf-8"))
        return cls(seed=digest, stream=stream)

    def fork(self, *keys: str | int) -> PCG32:
        """Create a child stream isolated from calls made on the parent or sibling streams."""
        return PCG32.from_key(self._root_seed, *keys)

    def next_u32(self) -> int:
        oldstate = self._state
        self._state = (oldstate * _MULT + self._inc) & _MASK64
        xorshifted = (((oldstate >> 18) ^ oldstate) >> 27) & _MASK32
        rot = (oldstate >> 59) & 31
        return ((xorshifted >> rot) | (xorshifted << ((-rot) & 31))) & _MASK32

    def uniform01(self) -> float:
        """Return a float in [0.0, 1.0) with 24-bit uniform spacing."""
        return (self.next_u32() >> 8) * (1.0 / 16777216.0)

    def uniform(self, low: float = 0.0, high: float = 1.0) -> float:
        return low + (high - low) * self.uniform01()

    def randint(self, low: int, high: int) -> int:
        """Inclusive integer in [low, high]."""
        if high < low:
            raise ValueError(f"randint high ({high}) < low ({low})")
        span = high - low + 1
        threshold = (0x100000000 - span) % span
        while True:
            r = self.next_u32()
            if r >= threshold:
                return low + (r % span)

    def bool(self, p: float = 0.5) -> bool:
        return self.uniform01() < p

    def normal(self, mean: float = 0.0, std: float = 1.0) -> float:
        """Box-Muller Gaussian sample."""
        u1 = max(self.uniform01(), 1e-7)
        u2 = self.uniform01()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return mean + std * z

    def truncated_normal(self, mean: float, std: float, low: float, high: float) -> float:
        if low >= high:
            return low
        for _ in range(32):
            v = self.normal(mean, std)
            if low <= v <= high:
                return v
        return max(low, min(high, mean))

    def lognormal(self, mu: float = 0.0, sigma: float = 0.5, low: float = 0.01, high: float = 100.0) -> float:
        v = math.exp(self.normal(mu, sigma))
        return max(low, min(high, v))

    def jitter(self, amount: float) -> float:
        return self.uniform(-amount, amount)

    def jitter_vec3(self, amount: float) -> tuple[float, float, float]:
        return (self.jitter(amount), self.jitter(amount), self.jitter(amount))

    def choice(self, items: Sequence[T]) -> T:
        if not items:
            raise ValueError("Cannot choose from empty sequence")
        return items[self.randint(0, len(items) - 1)]

    def weighted_choice(self, items: Sequence[T], weights: Sequence[float]) -> T:
        if len(items) != len(weights) or not items:
            raise ValueError("items and weights must be non-empty and equal length")
        total = sum(max(0.0, w) for w in weights)
        if total <= 0.0:
            return items[0]
        r = self.uniform(0.0, total)
        acc = 0.0
        for item, w in zip(items, weights):
            acc += max(0.0, w)
            if r <= acc:
                return item
        return items[-1]

    def shuffle(self, items: list[T]) -> list[T]:
        out = list(items)
        for i in range(len(out) - 1, 0, -1):
            j = self.randint(0, i)
            out[i], out[j] = out[j], out[i]
        return out
