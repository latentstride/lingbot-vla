from __future__ import annotations

import math
import random

import yaml

from ..config import EvalConfig
from ..eval.storage import atomic_write, identity, json_bytes
from ..protocol import require
from .libero import LiberoBackend

CONDITIONS = ("clean", "pos_shift", "lighting_color", "distractor")
CORE = EvalConfig(
    task_ids=(0, 2, 4, 6, 8),
    init_states=(0, 1, 2, 3, 4),
    minimum_states=5,
    warmup_steps=10,
    max_steps=220,
    replan_steps=5,
    smoke=False,
)


def load_ood(path):
    plan = yaml.safe_load(path.read_text())
    require(
        plan["schema_version"] == 1 and set(plan["conditions"]) == set(CONDITIONS),
        "Invalid OOD plan",
    )
    config = dict(plan["eval"])
    for key in ("task_ids", "init_states", "modes", "delays_ms"):
        config[key] = tuple(config[key])
    require(EvalConfig(**config) == CORE, "OOD requires the fixed matched core matrix")
    return plan


def condition_seed(plan, condition, task, init):
    return int(identity([plan["condition_seed"], condition, task, init])[:15], 16)


def candidates(seed, interval, trials):
    rng = random.Random(seed)
    for _ in range(trials):
        angle = rng.uniform(0, math.tau)
        radius = rng.uniform(*interval)
        yield radius * math.cos(angle), radius * math.sin(angle)


def body_contains(model, root, body):
    while body > root:
        body = int(model.body_parentid[body])
    return body == root


def contacts(sim, root, table_geom):
    foreign = set()
    table_penetration = 0.0
    model = sim.model
    for i in range(sim.data.ncon):
        contact = sim.data.contact[i]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        a, b = (body_contains(model, root, int(model.geom_bodyid[g])) for g in (g1, g2))
        if a == b or float(contact.dist) > 0:
            continue
        geom = g2 if a else g1
        if geom == table_geom:
            table_penetration = max(table_penetration, -float(contact.dist))
        else:
            foreign.add(geom)
    return foreign, table_penetration


def move_object(env, object_name, params, safety, seed):
    sim = env.sim
    model, data = sim.model, sim.data
    root = env.env.obj_body_id[object_name]
    (joint,) = env.env.objects_dict[object_name].joints
    original = data.get_joint_qpos(joint).copy()
    require(len(original) == 7, "OOD can only move calibrated free-joint objects")
    table = model.geom_name2id("table_collision")
    center, size = data.geom_xpos[table], model.geom_size[table]
    edge = params["footprint_m"] + safety["edge_margin_m"]
    _, penetration = contacts(sim, root, table)
    accepted = False
    try:
        for attempt, (dx, dy) in enumerate(candidates(seed, params["radius_m"], safety["trials"])):
            pose = original.copy()
            pose[0] += dx
            pose[1] += dy
            if not all(abs(pose[i] - center[i]) + edge <= size[i] for i in range(2)):
                continue
            data.set_joint_qpos(joint, pose)
            sim.forward()
            foreign, depth = contacts(sim, root, table)
            if (
                foreign
                or depth > penetration + safety["penetration_tolerance_m"]
                or env.check_success()
            ):
                continue
            accepted = True
            return {
                "object": object_name,
                "trial": attempt,
                "delta_xy_m": [dx, dy],
                "original_xyz_m": [float(v) for v in original[:3]],
                "applied_xyz_m": [float(v) for v in pose[:3]],
                "table_penetration_m": depth,
                "foreign_contact_count": len(foreign),
            }
    finally:
        if not accepted:
            data.set_joint_qpos(joint, original)
            sim.forward()
    raise ValueError(
        f"No legal fixed-distribution OOD placement for {object_name}; refuse to skip the episode"
    )


def lighting(env, params):
    model = env.sim.model
    geom = model.geom_name2id("table_visual")
    material = int(model.geom_matid[geom])
    require(
        material >= 0 and len(model.light_diffuse) > 0, "Missing tabletop material or scene lights"
    )
    before = model.mat_rgba[material, :3].copy()
    model.mat_rgba[material, :3] *= params["table_rgb_multiplier"]
    model.light_diffuse[:] *= params["diffuse_multiplier"]
    model.light_ambient[:] *= params["ambient_multiplier"]
    return {
        "table_rgb_before": before.tolist(),
        "table_rgb_after": model.mat_rgba[material, :3].tolist(),
        "lights": int(len(model.light_diffuse)),
        **params,
    }


def perturb(env, plan, condition, task, init):
    require(not env.check_success(), "Official initial state already satisfies the goal")
    seed = condition_seed(plan, condition, task, init)
    params = plan["conditions"][condition]
    result = {}
    if condition == "lighting_color":
        result = lighting(env, params)
    elif condition != "clean":
        if condition == "pos_shift":
            obj = params["object"]
        else:
            obj = params["task_6_object"] if task == 6 else params["default_object"]
        result = move_object(env, obj, params, plan["placement"], seed)
    env.sim.forward()
    require(not env.check_success(), "Perturbed initial state already satisfies the goal")
    return {
        "condition": condition,
        "task_id": task,
        "init_state_index": init,
        "seed": seed,
        "initial_success": False,
        **result,
    }


class OODBackend:
    def __init__(self, config, plan, condition, receipts):
        self.backend = LiberoBackend.load(config)
        self.plan, self.condition, self.receipts = plan, condition, receipts

    def open(self, task, init):
        plant = self.backend.open(task, init)

        def reset_hook(env, raw):
            receipt = perturb(env, self.plan, self.condition, task, init)
            receipt["official_state_digest"] = plant.init_state_digest
            path = self.receipts / f"{task}-{init}.json"
            data = json_bytes(receipt)
            if path.exists():
                require(path.read_bytes() == data, "Resumed OOD placement differs from its receipt")
            else:
                atomic_write(path, data)
            if self.condition == "clean":
                return raw
            env._update_observables(force=True)
            return env.env._get_observations(force_update=True)

        plant.reset_hook = reset_hook
        return plant


def ood_config(plan):
    require(plan["schema_version"] == 1, "Invalid OOD schema")
    return CORE
