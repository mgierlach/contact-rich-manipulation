"""Fragile-retail object categories with hidden per-instance physical parameters.

Appearance (shape, colour, size) identifies the CATEGORY only. Within a category, mass, friction,
softness and crush force vary per instance and are hidden from vision. So the grip force that is
'just enough' (hold without slipping, below the crush force) has to be inferred from touch, or
guessed from category averages (the vision-only baseline).

Required grip to hold against gravity with two pads:  F_min = m * g * safety / (2 * mu).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.81


@dataclass(frozen=True)
class Category:
    name: str
    geom: str            # MJCF geom type
    size: tuple          # MJCF size (half-sizes; cylinder: radius, half-height)
    rgba: tuple
    mass: tuple          # (lo, hi) kg
    mu: tuple            # (lo, hi) sliding friction
    soft: tuple          # (lo, hi) contact solref timeconst (s); larger = softer
    crush: tuple         # (lo, hi) N of summed pad normal force that destroys the item
    description: str


CATEGORIES: dict[str, Category] = {c.name: c for c in [
    Category("crisps_bag", "box", (0.016, 0.03, 0.035), (0.95, 0.75, 0.1, 1), (0.02, 0.05), (0.5, 0.9), (0.015, 0.03),
             (2.5, 6.0), "light, soft, crushable"),
    Category("egg_carton", "box", (0.018, 0.025, 0.022), (0.85, 0.8, 0.7, 1), (0.05, 0.12), (0.4, 0.8), (0.01, 0.02),
             (2.0, 5.0), "rigid but fragile"),
    Category("bottle", "cylinder", (0.02, 0.035), (0.2, 0.5, 0.9, 0.8), (0.12, 0.45), (0.2, 0.5), (0.01, 0.02),
             (25.0, 40.0), "heavy, slippery, robust"),
    Category("fruit", "sphere", (0.022,), (0.9, 0.3, 0.2, 1), (0.08, 0.16), (0.5, 0.8), (0.02, 0.04),
             (6.0, 14.0), "soft, bruises"),
    Category("box", "box", (0.018, 0.022, 0.035), (0.6, 0.45, 0.3, 1), (0.05, 0.2), (0.5, 0.9), (0.01, 0.02),
             (25.0, 40.0), "rigid, robust"),
]}


@dataclass
class Instance:
    category: str
    mass: float
    mu: float
    soft: float
    crush: float

    def f_min(self, safety: float = 1.5) -> float:
        return self.mass * G * safety / (2 * self.mu)

    def as_dict(self) -> dict:
        return dict(category=self.category, mass=self.mass, mu=self.mu, soft=self.soft, crush=self.crush,
                    f_min=self.f_min())


def sample_instance(cat: str, rng: np.random.Generator) -> Instance:
    c = CATEGORIES[cat]
    u = lambda r: float(rng.uniform(*r))
    return Instance(cat, u(c.mass), u(c.mu), u(c.soft), u(c.crush))


def category_mean(cat: str) -> Instance:
    c = CATEGORIES[cat]
    mid = lambda r: float(np.mean(r))
    return Instance(cat, mid(c.mass), mid(c.mu), mid(c.soft), mid(c.crush))
