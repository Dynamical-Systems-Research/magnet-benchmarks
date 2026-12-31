"""Save a factory, hidden state included, and restore it exactly. Host only."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np

from .world import FactoryWorld, MachineRuntimeState, MaterialLot, Order, Specimen


def encode(value):
    def convert(x):
        if isinstance(x, np.random.Generator):
            return x.bit_generator.state
        if isinstance(x, (np.ndarray, np.generic)):
            return x.tolist()
        return asdict(x)

    return json.dumps(value, default=convert, allow_nan=False, separators=(",", ":"))


def restore(state):
    data = json.loads(state)
    world = FactoryWorld(seed=data["seed"])
    world.rng.bit_generator.state = data.pop("rng")
    for key, cls in (
        ("equipment", MachineRuntimeState),
        ("material_lots", MaterialLot),
        ("specimens", Specimen),
        ("orders", Order),
    ):
        data[key] = {k: cls(**v) for k, v in data[key].items()}
    # Earlier checkpoints predate the inventory expansion. Only backfill
    # informational entries. Never unlock or reset an operational machine.
    for key, machine in world.equipment.items():
        if machine.status == "unsupported":
            data["equipment"][key] = machine
    vars(world).update(data)
    return world
