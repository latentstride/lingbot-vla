from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from lingbot_benchmark.phase3.checkpoint import completed_steps, put, reopen_journal, verify
from lingbot_benchmark.phase3.data import HELD_OUT_TASKS, TRAIN_TASKS, plan_split
from lingbot_benchmark.phase3.peft import parameter_group, trainable
from lingbot_benchmark.phase3.report import compare
from lingbot_benchmark.sim.ood import CONDITIONS, candidates, condition_seed, load_ood, move_object

REPO = Path(__file__).resolve().parents[1]


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_locked_ood_plan_and_disjoint_demo_split(tmp_path):
    plan = load_ood(REPO / "configs/eval/spatial_ood.yaml")
    assert len(CONDITIONS) == 4
    seeds = {
        condition_seed(plan, axis, task, init)
        for axis in CONDITIONS
        for task in plan["eval"]["task_ids"]
        for init in plan["eval"]["init_states"]
    }
    assert len(seeds) == 100
    draws = list(candidates(7, (0.08, 0.13), 64))
    assert draws == list(candidates(7, (0.08, 0.13), 64))
    (tmp_path / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.0",
                "fps": 10,
                "chunks_size": 1000,
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            }
        )
    )
    tasks = TRAIN_TASKS + HELD_OUT_TASKS
    write_lines(tmp_path / "tasks.jsonl", [{"task": str(t), "task_index": t} for t in tasks])
    write_lines(
        tmp_path / "episodes.jsonl",
        [
            {"episode_index": n, "length": 110, "tasks": [str(t)]}
            for n, t in enumerate(t for task in tasks for t in [task] * 35)
        ],
    )
    split = plan_split(tmp_path)
    assert len(split["train"]) == 120 and len(split["validation"]) == 30
    assert {r["task"] for r in split["train"] + split["validation"]} == set(TRAIN_TASKS)
    assert not (
        {r["episode"] for r in split["train"]} & {r["episode"] for r in split["validation"]}
    )
    assert split == plan_split(tmp_path)


def test_ood_candidate_is_rejected_on_contact_or_initial_success():
    pose = [0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0]
    sim_data = SimpleNamespace(
        geom_xpos=[[0.0, 0.0, 0.9]],
        ncon=0,
        contact=[],
        get_joint_qpos=lambda _: pose,
        set_joint_qpos=lambda _, value: pose.__setitem__(slice(None), value),
    )
    sim = SimpleNamespace(
        model=SimpleNamespace(
            geom_name2id=lambda _: 0,
            geom_size=[[0.5, 0.5, 0.025]],
            geom_bodyid=[0, 1, 2],
            body_parentid=[0, 0, 0],
        ),
        data=sim_data,
        forward=lambda: None,
    )
    env = SimpleNamespace(
        sim=sim,
        check_success=lambda: False,
        env=SimpleNamespace(
            obj_body_id={"plate_1": 1}, objects_dict={"plate_1": SimpleNamespace(joints=["joint"])}
        ),
    )
    params = {"radius_m": [0.08, 0.13], "footprint_m": 0.09}
    safety = {"edge_margin_m": 0.02, "penetration_tolerance_m": 0.001, "trials": 64}
    evidence = move_object(env, "plate_1", params, safety, 7)
    assert pose[:2] == evidence["delta_xy_m"] and pose[2:] == [0.9, 1.0, 0.0, 0.0, 0.0]
    saved = pose.copy()
    env.check_success = lambda: True
    with pytest.raises(ValueError, match="No legal"):
        move_object(env, "plate_1", params, safety, 7)
    assert pose == saved
    env.check_success = lambda: False
    sim_data.ncon = 1
    sim_data.contact = [SimpleNamespace(geom1=1, geom2=2, dist=-0.003)]
    with pytest.raises(ValueError, match="No legal"):
        move_object(env, "plate_1", params, safety, 7)
    assert pose == saved


def test_peft_scope_is_explicit_and_frozen_vision_for_both_arms():
    vision = ("PaliGemma", "img", "encoder", "kernel")
    lora = ("PaliGemma", "llm", "layers", "attn", "q_einsum", "lora_a")
    expert = ("PaliGemma", "llm", "layers", "attn", "kv_einsum_1", "w")
    main = ("PaliGemma", "llm", "layers", "attn", "kv_einsum", "w")
    head = ("action_in_proj", "kernel")
    assert [parameter_group(p) for p in (vision, lora, expert, main, head)] == [
        "frozen",
        "vlm_lora",
        "action_expert",
        "frozen",
        "action_head",
    ]
    assert all(trainable("vlm_lora", p) for p in (lora, expert, head))
    assert [trainable("expert_only", p) for p in (vision, lora, expert, main, head)] == [
        False,
        False,
        True,
        False,
        True,
    ]


def test_checkpoint_integrity_and_rollback_of_uncommitted_journal(tmp_path):
    journal = tmp_path / "steps.jsonl"
    write_lines(journal, [{"step": 0, "validation_loss": 0.4}])
    with journal.open("a") as stream:
        stream.writelines(json.dumps({"step": i, "loss": 0.3}) + "\n" for i in range(1, 4))
    with journal.open("ab") as stream:
        stream.write(b'{"step":4')
    reopen_journal(journal, 2)
    assert [json.loads(row)["step"] for row in journal.read_text().splitlines()] == [0, 1, 2]
    source = tmp_path / "sample.npz"
    source.write_bytes(b"small controlled checkpoint")
    dest = tmp_path / "arm" / "2" / "params.npz"
    proof = put(source, dest, lambda: None)
    verify(dest, proof, lambda: None)
    assert completed_steps(tmp_path / "arm") == []
    (dest.parent / "complete.json").write_text("{}")
    assert completed_steps(tmp_path / "arm") == [2]
    dest.write_bytes(b"x" * proof["bytes"])
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        verify(dest, proof, lambda: None)


def test_paired_ood_comparison_rejects_mismatched_perturbations():
    row = {"success": True, "seed": 7, "bddl_digest": "d", "init_state_digest": "i"}
    a = {(0, 0): (row, "receipt")}
    b = {(0, 0): ({**row, "success": False}, "receipt")}
    assert compare(a, b, same_axis=True)["discordant_losses"] == 1
    b[0, 0] = row, "different"
    with pytest.raises(ValueError, match="Different perturbations"):
        compare(a, b, same_axis=True)


def test_phase3_staged_budget_and_clean_notebook(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    budget = import_module("phase3_budget")
    monkeypatch.setattr(budget.time, "time", lambda: 1000.0)
    settings = {
        "rate": 13.50,
        "minutes": 30.0,
        "phase3_meter_used_cu": 6.5,
        "session_started_epoch": 950.0,
    }
    prior, rate, seconds = budget.reserve("train_smoke", settings, 6.0)
    assert prior == 6.5 and budget.cu(seconds, rate) == pytest.approx(1.5)
    with pytest.raises(ValueError, match="hourly rate"):
        budget.reserve("train_smoke", {**settings, "rate": 13.51}, 0)
    with pytest.raises(ValueError, match="teardown"):
        budget.reserve("train_smoke", settings, 7.5)
    _, rate, seconds = budget.reserve(
        "train_smoke",
        {
            **settings,
            "rate": 2.73,
            "minutes": 60.0,
            "phase3_meter_used_cu": 1.64,
            "session_cu_before_training": 0.04,
        },
        1.64,
    )
    assert 0.04 + budget.cu(seconds + 50, rate) == pytest.approx(2.0)
    for stage, limit in (("train_formal", 5.0), ("evaluate_formal", 7.0)):
        formal = {
            **settings,
            "rate": 2.73,
            "minutes": 180.0,
            "stage_meter_used_cu": 0.75,
        }
        _, rate, seconds = budget.reserve(stage, formal, 0)
        assert 0.75 + budget.cu(seconds + 50, rate) == pytest.approx(limit)
        with pytest.raises(ValueError, match="earlier spend"):
            budget.reserve(stage, {**formal, "stage_meter_used_cu": None}, 0)
        with pytest.raises(ValueError, match="hourly rate"):
            budget.reserve(stage, {**formal, "rate": 2.74}, 0)
    source = json.loads((REPO / "notebooks/03_phase3_ood_peft.ipynb").read_text())
    code = [cell for cell in source["cells"] if cell["cell_type"] == "code"]
    for cell in code:
        compile("".join(cell["source"]), cell["id"], "exec")
        assert cell["execution_count"] is None and cell["outputs"] == []
    assert len([cell for cell in code if "_APPROVED = False" in "".join(cell["source"])]) == len(
        budget.STAGES
    )


def test_phase3_smoke_uses_fixed_validation_and_projects_at_live_training_rate(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    budget = import_module("phase3_budget")
    controller = import_module("phase3_colab")
    validation = {
        "validation_loss": 0.5,
        "validation_episode": 42,
        "validation_frame": 15,
        "validation_seconds": 2.0,
    }
    rows = [{"step": 0, **validation}]
    rows.extend(
        {"step": step, "step_seconds": 1.0, "loss": 0.2, "grad_norm": 0.1} for step in range(1, 11)
    )
    rows[-1].update({**validation, "validation_loss": 0.4})
    journals = {arm: [row.copy() for row in rows] for arm in controller.ARMS}
    for arm in controller.smoke_metrics(journals).values():
        assert arm["validation_loss_step_0"] == 0.5
        assert arm["validation_loss_step_10"] == 0.4
    receipt = {
        "verification_seconds": 5,
        "load_seconds": 10,
        "reload_seconds": 15,
        "checkpoint_seconds": [10],
    }
    projection = budget.projection(
        7.55,
        {"rate": 2.73, "elapsed_seconds": 1800},
        13.50,
        60,
        dict.fromkeys(controller.ARMS, receipt),
        journals,
    )
    assert [row["optimizer_steps_per_arm"] for row in projection["estimates"]] == [200, 100, 50]
    l4_projection = budget.projection(
        3.64,
        {"rate": 2.73, "elapsed_seconds": 1800},
        2.73,
        60,
        dict.fromkeys(controller.ARMS, receipt),
        journals,
    )
    for estimate in l4_projection["estimates"]:
        assert estimate["training_cu"] == pytest.approx(estimate["training_seconds"] * 2.73 / 3600)
    journals["expert_only"][-1]["validation_frame"] = 16
    with pytest.raises(ValueError, match="same fixed held-out sample"):
        controller.smoke_metrics(journals)


def test_phase3_gpu_admission(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    controller = import_module("phase3_colab")
    result = SimpleNamespace(stdout="NVIDIA L4, 23034, 0\n")
    monkeypatch.setattr(controller, "command", lambda *args, **kwargs: result)
    assert controller.training_inventory(allow_l4=True)[0] == "NVIDIA L4"
    with pytest.raises(ValueError, match="Unapproved training GPU"):
        controller.training_inventory(allow_l4=False)
    result.stdout = "Tesla T4, 15360, 0\n"
    with pytest.raises(ValueError, match="Unapproved training GPU"):
        controller.training_inventory(allow_l4=True)
    result.stdout = "NVIDIA A100-SXM4-40GB, 40960, 0\n"
    assert controller.training_inventory(allow_l4=False)[1] == pytest.approx(42949.67296)
    result.stdout += result.stdout
    with pytest.raises(ValueError, match="exactly one"):
        controller.training_inventory(allow_l4=True)


def test_formal_admission_keeps_approved_smoke_checkpoint_identity(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    controller = import_module("phase3_colab")
    monkeypatch.setattr(controller, "revision", lambda repo: "formal-revision")

    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return controller.file_hash(path)

    project = tmp_path / "drive"
    report = project / controller.REPORTS
    smoke = controller.REVIEWED_SMOKE_REVISION
    arms = {}
    for arm in controller.ARMS:
        run = {"revision": smoke, "arm": arm}
        arms[arm] = {"run": run, "checkpoint_reloaded": True}
        root = project / controller.CHECKPOINTS / arm
        write(root / "trained-10.json", arms[arm])
        write(root / "10/complete.json", {"step": 10, "run": run})
    gate = {
        "revision": smoke,
        "arms": arms,
        "admissible_optimizer_steps": [200],
        "dataset_sha256": write(project / controller.DATA / "dataset_ready.json", {}),
        "ood_sha256": controller.file_hash(REPO / "configs/eval/spatial_ood.yaml"),
        "baseline_sha256": write(report / "baseline_pi05.json", {}),
        "estimates": [{"optimizer_steps_per_arm": 200, "training_seconds": 3600}],
        "hot_step_p95_seconds": dict.fromkeys(controller.ARMS, 1),
    }
    settings = {
        "stage31_sha256": write(report / "stage31_gate.json", gate),
        "formal_steps": 200,
        "rate": 2.73,
    }
    receipt = {"reserved_seconds": 3600, "prior_cu": 3.0}
    assert controller.formal_admission(REPO, project, settings, "train_formal", receipt) == (
        200,
        smoke,
    )
    write(project / controller.CHECKPOINTS / "vlm_lora/10/complete.json", {"run": {}})
    with pytest.raises(ValueError, match="Checkpoint ancestry"):
        controller.formal_admission(REPO, project, settings, "train_formal", receipt)
