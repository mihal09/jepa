"""Results that are older than a configuration field.

A result file stores the configuration it was made with. A field that joins a configuration
later is missing from the files made before it. Those runs were made by code that behaved the
way today's code does at the field's neutral value, so that value is filled in before two
configurations are compared. Older results then still count as made with the same
configuration: the runner goes on skipping them as finished, and the report does not warn that
the seeds of one condition differ.

A new field therefore needs two things: a default that changes nothing, and an entry here.
"""

from __future__ import annotations

# kind of run -> field -> the value at which the code does what it did before the field existed
LATER_FIELDS: dict[str, dict[str, object]] = {
    "flat": {
        "reg_mix": 0.5,  # read only by reg_mode "mixed", which is newer too
        "prime_steps": 0,
        "prime_only": False,
        "anchor_start": 0,
        "data_seed": -1,
        "noise_seed": -1,
        "reg_ramp": 0,
        "pred_first": 0,
        "idm_kind": "pair",
        "idm_span": 1,
        "idm_noise": 0.1,  # read only by idm_kind "ridge", which is newer too
        "touch_w": 0.0,
        "prime_background": "same",
        "context": 1,
        "train_episodes": 0,
        "replay": 0.0,
        "replay_pool": 2048,  # read only with replay > 0
        "replay_top": 0.25,
    },
}


# The same for the world's configuration, which flat and hierarchical runs store under "world".
LATER_WORLD_FIELDS: dict[str, object] = {
    "agent_radius": 1.3,  # the blob radii used to be constants of the renderer
    "distractor_radius": 2.0,
    "egocentric": False,
    "camera": "agent",  # read only with a moving camera, which is newer too
    "camera_gain": 1.0,
    "reward_reach": 0.0,
}


def with_later_fields(kind: str | None, config: dict) -> dict:
    """A configuration as a result file stores it, completed with the fields added since."""
    done = {**LATER_FIELDS.get(kind or "", {}), **config}
    world = done.get("world")
    if isinstance(world, dict):
        done["world"] = {**LATER_WORLD_FIELDS, **world}
    return done
