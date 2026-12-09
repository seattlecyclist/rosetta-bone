"""Write N samples per eval prompt from one system, as JSONL the judge reads.

Systems:
  --adapter-run DIR [--checkpoint ITER]   fine-tuned Llama, optionally at a saved checkpoint
  --base-with-persona                     plain base model, persona as the system prompt
  --claude MODEL                          a Claude model, persona as the system prompt

Usage:
  uv run python scripts/generate_samples.py \
      --adapter-run data/adapters/llama31-8b-storyteller-v1/20260516T195645Z \
      --checkpoint 200 --out it200.jsonl
  uv run python scripts/generate_samples.py --base-with-persona --out llama-prompted.jsonl
  uv run python scripts/generate_samples.py --claude claude-sonnet-5-5 --out sonnet-prompted.jsonl
"""

from __future__ import annotations

import argparse
import importlib
import json
import tempfile
from pathlib import Path

import yaml

from rosetta_bone.common.config import load_config
from rosetta_bone.storyteller.infer.generate import _format_prompt


def checkpoint_dir(run: Path, iteration: int | None, scratch: Path) -> Path:
    if iteration is None:
        return run
    weights = run / f"{iteration:07d}_adapters.safetensors"
    if not weights.exists():
        raise SystemExit(f"no checkpoint {weights}")
    target = scratch / f"{run.name}-{iteration:07d}"
    target.mkdir(parents=True, exist_ok=True)
    sources = (
        ("adapters.safetensors", weights),
        ("adapter_config.json", run / "adapter_config.json"),
    )
    for name, src in sources:
        link = target / name
        if not link.exists():
            link.symlink_to(src.resolve())
    return target


def local_writer(cfg, adapter: Path | None, system: str | None):
    from mlx_lm import generate as mlx_generate
    from mlx_lm import load as mlx_load
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    if adapter is None:
        model, tokenizer = mlx_load(cfg.train.base_model)
    else:
        model, tokenizer = mlx_load(cfg.train.base_model, adapter_path=str(adapter))
    sampler = make_sampler(temp=cfg.infer.temperature, top_p=cfg.infer.top_p)
    processors = make_logits_processors(repetition_penalty=cfg.infer.repetition_penalty)

    def write(user: str) -> str:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": user})
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return mlx_generate(
            model, tokenizer, prompt=prompt, max_tokens=cfg.infer.max_tokens,
            sampler=sampler, logits_processors=processors, verbose=False,
        )

    return write


def claude_writer(cfg, model: str, system: str):
    from anthropic import Anthropic
    from dotenv import load_dotenv

    load_dotenv()
    client = Anthropic()

    def write(user: str) -> str | None:
        reply = client.messages.create(
            model=model, max_tokens=8192, system=system,
            messages=[{"role": "user", "content": user}],
        )
        if reply.stop_reason != "end_turn":
            # A cut-off or refused story would be judged as a glitch and
            # paid for twice (once to write, once to judge). Leave it out;
            # re-running the script writes only the missing rows.
            print(f"  skipped: stop_reason={reply.stop_reason}", flush=True)
            return None
        return "".join(block.text for block in reply.content if block.type == "text")

    return write


def main() -> None:
    parser = argparse.ArgumentParser()
    system = parser.add_mutually_exclusive_group(required=True)
    system.add_argument("--adapter-run", type=Path)
    system.add_argument("--base-with-persona", action="store_true")
    system.add_argument("--claude")
    parser.add_argument("--checkpoint", type=int)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval-set", type=Path, default=Path("config/eval_prompts.yaml"))
    parser.add_argument("--config", type=Path, default=Path("config/default.toml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    persona = importlib.import_module(cfg.persona.module).PERSONA
    prompts = yaml.safe_load(args.eval_set.read_text())

    if args.adapter_run:
        scratch = Path(tempfile.mkdtemp(prefix="rb-ckpt-"))
        write = local_writer(cfg, checkpoint_dir(args.adapter_run, args.checkpoint, scratch), None)
    elif args.base_with_persona:
        write = local_writer(cfg, None, persona)
    else:
        write = claude_writer(cfg, args.claude, persona)

    done = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            row = json.loads(line)
            done.add((row["prompt"], row["sample"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as fh:
        for sample in range(args.samples):
            for entry in prompts:
                if (entry["prompt"], sample) in done:
                    continue
                instruction = _format_prompt(entry["prompt"], entry.get("form", "diary"))
                story = write(instruction)
                if story is None:
                    continue
                row = {
                    "prompt": entry["prompt"], "form": entry.get("form", "diary"),
                    "category": entry.get("category"), "sample": sample,
                    "instruction": instruction, "story": story,
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(f"{args.out.name} sample {sample} {entry['prompt']}", flush=True)


if __name__ == "__main__":
    main()
