from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("models/lingbot-vla/lingbot-vla")
ARGUMENTS = SOURCE / "lingbotvla/utils/arguments.py"
TRAINER = SOURCE / "tasks/vla/train_lingbotvla.py"
BASELINE = SOURCE / "configs/vla/libero_keepall_vlm_baseline_lr5e5.yaml"
MODEL_DEFAULTS = (
    "use_lm_head",
    "vocab_size",
    "split_gate_liner",
    "nosplit_gate_liner",
    "separate_time_proj",
    "final_norm_adanorm",
    "drop_attn_list",
    "drop_mlp_list",
    "llm_drop_attn_list",
    "llm_drop_mlp_list",
    "expert_drop_attn_list",
    "expert_drop_mlp_list",
)
TRAIN_DEFAULTS = (
    "chunk_size",
    "enable_expert_vision",
    "expert_vision_type",
    "vlm_causal",
    "align_params",
)
HF_FIELDS = (
    "chunk_size",
    "n_action_steps",
    "max_state_dim",
    "max_action_dim",
    "num_steps",
    "resize_imgs_with_padding",
    "empty_cameras",
    "train_state_proj",
    "train_expert_only",
    "use_cache",
)


def literal_defaults(raw, class_name, names):
    definition = next(
        node
        for node in ast.parse(raw.decode()).body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    defaults = {}
    for node in definition.body:
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
            continue
        if node.target.id not in names:
            continue
        if not isinstance(node.value, ast.Call):
            defaults[node.target.id] = ast.literal_eval(node.value)
            continue
        arguments = {keyword.arg: keyword.value for keyword in node.value.keywords}
        if "default" in arguments:
            defaults[node.target.id] = ast.literal_eval(arguments["default"])
        elif (
            isinstance(arguments.get("default_factory"), ast.Name)
            and arguments["default_factory"].id == "dict"
        ):
            defaults[node.target.id] = {}
        else:
            raise ValueError(f"Unsupported static default for {class_name}.{node.target.id}")
    if set(defaults) != set(names):
        raise ValueError(f"Incomplete pinned defaults for {class_name}")
    return defaults


def synthesize(checkout, hf_config, output):
    spec = yaml.safe_load((ROOT / "configs/models/lingbot4b_libero.yaml").read_text())
    assets = json.loads((ROOT / "configs/models/lingbot_assets.json").read_text())["assets"]
    pinned_hf = next(item for item in assets if item["path"] == "weights/config.json")
    raw_hf = hf_config.read_bytes()
    blob = hashlib.sha1(f"blob {len(raw_hf)}\0".encode() + raw_hf).hexdigest()
    if blob != pinned_hf["checksum"] or len(raw_hf) != pinned_hf["bytes"]:
        raise ValueError("Hugging Face config.json does not match the reviewed model revision")
    hf = json.loads(raw_hf)
    revision = spec["code_rev"]
    sources = {
        str(path): subprocess.check_output(
            ["git", "-C", str(checkout), "show", f"{revision}:{path}"]
        )
        for path in (ARGUMENTS, TRAINER, BASELINE)
    }
    export = {"model": {}, "train": {}, "data": {}}
    provenance = {}

    def populate(section, fields, source):
        export[section].update(fields)
        provenance.update({f"{section}.{key}": source for key in fields})

    for section, path, class_name, fields in (
        ("model", ARGUMENTS, "ModelArguments", MODEL_DEFAULTS),
        ("train", TRAINER, "MyTrainingArguments", TRAIN_DEFAULTS),
        ("data", TRAINER, "MyDataArguments", ("img_size",)),
    ):
        populate(
            section,
            literal_defaults(sources[str(path)], class_name, fields),
            f"{path}:{class_name}",
        )

    baseline = yaml.safe_load(sources[str(BASELINE)])
    populate(
        "model",
        {
            key: baseline["model"][key]
            for key in (
                "post_training",
                "adanorm_time",
                "old_adanorm",
                "llm_drop_attn_list",
                "llm_drop_mlp_list",
            )
        },
        str(BASELINE),
    )
    populate(
        "train",
        {
            key: baseline["train"][key]
            for key in (
                "action_dim",
                "max_state_dim",
                "max_action_dim",
                "loss_type",
                "norm_qkv",
                "tokenizer_max_length",
                "freeze_vision_encoder",
            )
        },
        str(BASELINE),
    )
    populate(
        "data",
        {
            key: baseline["data"][key]
            for key in (
                "data_name",
                "norm_type",
                "norm_stats_file",
            )
        },
        str(BASELINE),
    )
    for name in ("chunk_size", "max_state_dim", "max_action_dim", "tokenizer_max_length"):
        if export["train"][name] != hf[name]:
            raise ValueError(f"VLADrop and the published checkpoint disagree on {name}")
    populate(
        "train",
        {key: hf[key] for key in HF_FIELDS},
        f"{pinned_hf['repo']}@{pinned_hf['revision']}:config.json",
    )
    populate(
        "model", {"tokenizer_path": spec["processor"]}, "pinned project processor configuration"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    document = yaml.safe_dump(export, sort_keys=True).encode()
    output.write_bytes(document)
    receipt = {
        "synthesized": True,
        "vladrop_revision": revision,
        "hf_revision": pinned_hf["revision"],
        "hf_config_git_blob_sha1": blob,
        "yaml_sha256": hashlib.sha256(document).hexdigest(),
        "source_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in sources.items()},
        "fields": provenance,
    }
    output.with_suffix(".provenance.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    )
    return receipt


def main():
    parser = argparse.ArgumentParser(
        description="Synthesize the pinned LingBot LIBERO inference export"
    )
    parser.add_argument("--vladrop-checkout", type=Path, required=True)
    parser.add_argument("--hf-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(synthesize(args.vladrop_checkout, args.hf_config, args.output)["yaml_sha256"])


if __name__ == "__main__":
    main()
