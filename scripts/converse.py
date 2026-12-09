"""Run the scripted 40-turn conversation (config/drift_conversation.yaml)
with one system, writing one JSONL row per turn.

Systems:
  llama-prompted    base model, persona as the system prompt
  llama-resend      as llama-prompted, persona re-sent as a system message
                    before every `resend_every`-th turn after the first
  it1000            v11 adapter at iteration 1,000, no system prompt
  it1000-persona    the same adapter with the persona as the system prompt
  claude:MODEL      a Claude model, persona as the system prompt

Usage:
  uv run python scripts/converse.py --system llama-prompted --conversations 0-4
  uv run python scripts/converse.py --system claude:claude-sonnet-5-5 \
      --conversations 0 --budget 4.5

Each conversation is data/drift/<system>/conv<c>.jsonl. A finished file is
skipped; a partial one is replayed from its rows and continued.
"""

from __future__ import annotations

import argparse
import importlib
import json
import tempfile
import time
from pathlib import Path

import yaml

from rosetta_bone.common.config import load_config
from rosetta_bone.storyteller.sft.cost import PRICE_TABLE
from rosetta_bone.storyteller.sft.prompt_builder import format_instruction

ADAPTER_RUN = Path("../rosetta_bone/data/adapters/llama31-8b-storyteller-v1/20260516T195645Z")
TURNS = 40


def user_turns(script: dict, conv: int) -> list[dict]:
    probes = script["probe_turns"]
    stimuli = script["stimuli"]
    turns = []
    for t in range(1, TURNS + 1):
        if t in probes:
            s = stimuli[(conv + probes.index(t)) % len(stimuli)]
            turns.append({"turn": t, "kind": "probe", "prompt": s["prompt"], "form": s["form"],
                          "category": s["category"],
                          "user": format_instruction(s["prompt"], s["form"])})
        else:
            turns.append({"turn": t, "kind": "filler", "user": script["filler"][t]})
    return turns


def checkpoint_dir(iteration: int) -> Path:
    target = Path(tempfile.mkdtemp(prefix="rb-ckpt-"))
    (target / "adapters.safetensors").symlink_to(
        (ADAPTER_RUN / f"{iteration:07d}_adapters.safetensors").resolve())
    (target / "adapter_config.json").symlink_to((ADAPTER_RUN / "adapter_config.json").resolve())
    return target


class LocalChat:
    def __init__(self, cfg, adapter: Path | None):
        from mlx_lm import load

        self.cfg = cfg
        if adapter is None:
            self.model, self.tokenizer = load(cfg.train.base_model)
        else:
            self.model, self.tokenizer = load(cfg.train.base_model, adapter_path=str(adapter))

    def start(self, seed: int) -> None:
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        mx.random.seed(seed)
        self.cache = make_prompt_cache(self.model)
        self.cached: list[int] = []

    def reply(self, messages: list[dict]) -> dict:
        from mlx_lm import stream_generate
        from mlx_lm.models.cache import trim_prompt_cache
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        full = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        common = 0
        for a, b in zip(self.cached, full, strict=False):
            if a != b:
                break
            common += 1
        common = min(common, len(full) - 1)
        trim_prompt_cache(self.cache, len(self.cached) - common)
        inf = self.cfg.infer
        tokens, text, finish = [], [], None
        for r in stream_generate(
            self.model, self.tokenizer, prompt=full[common:], max_tokens=inf.max_tokens,
            sampler=make_sampler(temp=inf.temperature, top_p=inf.top_p),
            logits_processors=make_logits_processors(repetition_penalty=inf.repetition_penalty),
            prompt_cache=self.cache,
        ):
            tokens.append(r.token)
            text.append(r.text)
            finish = r.finish_reason
        self.cached = (full + tokens)[: self.cache[0].offset]
        return {"reply": "".join(text), "finish": finish, "context_tokens": len(full),
                "reply_tokens": len(tokens)}


class ClaudeChat:
    def __init__(self, model: str, budget: float, spent_file: Path):
        from anthropic import Anthropic
        from dotenv import load_dotenv

        load_dotenv()
        self.client = Anthropic()
        self.model = model
        self.rates = PRICE_TABLE[model]
        self.budget = budget
        self.spent_file = spent_file

    def start(self, seed: int) -> None:
        pass

    def spent(self) -> float:
        if not self.spent_file.exists():
            return 0.0
        lines = self.spent_file.read_text().splitlines()
        return sum(json.loads(line)["cost_usd"] for line in lines)

    def reply(self, messages: list[dict]) -> dict:
        if self.spent() >= self.budget:
            raise SystemExit(f"budget ${self.budget:.2f} reached (${self.spent():.2f} spent)")
        system = messages[0]["content"]
        convo = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
                 for m in messages[1:]]
        convo[-1]["content"][0]["cache_control"] = {"type": "ephemeral"}
        for attempt in range(3):
            msg = self.client.messages.create(
                model=self.model, max_tokens=8192,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=convo,
            )
            u = msg.usage
            usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                     "cache_read_input_tokens": u.cache_read_input_tokens or 0,
                     "cache_creation_input_tokens": u.cache_creation_input_tokens or 0}
            cost = (usage["input_tokens"] * self.rates["input"]
                    + usage["output_tokens"] * self.rates["output"]
                    + usage["cache_read_input_tokens"] * self.rates["cache_read"]
                    + usage["cache_creation_input_tokens"] * self.rates["cache_creation"]) / 1e6
            with self.spent_file.open("a") as fh:
                fh.write(json.dumps({"model": self.model, "cost_usd": cost, **usage}) + "\n")
            if msg.stop_reason == "end_turn":
                text = "".join(b.text for b in msg.content if b.type == "text")
                return {"reply": text, "finish": msg.stop_reason, "usage": usage,
                        "cost_usd": cost, "attempts": attempt + 1}
            print(f"  retry: stop_reason={msg.stop_reason}", flush=True)
        raise SystemExit("three replies in a row did not end_turn")


def parse_range(spec: str) -> list[int]:
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True)
    parser.add_argument("--conversations", default="0-4")
    parser.add_argument("--budget", type=float, default=4.5,
                        help="Stop Claude calls once data/drift/claude-spend.jsonl reaches this.")
    parser.add_argument("--script", type=Path, default=Path("config/drift_conversation.yaml"))
    parser.add_argument("--config", type=Path, default=Path("config/default.toml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/drift"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    persona = importlib.import_module(cfg.persona.module).PERSONA
    script = yaml.safe_load(args.script.read_text())
    name = args.system

    system_prompt = None if name == "it1000" else persona
    resend = script["resend_every"] if name == "llama-resend" else None
    if name in ("llama-prompted", "llama-resend"):
        chat = LocalChat(cfg, None)
    elif name in ("it1000", "it1000-persona"):
        chat = LocalChat(cfg, checkpoint_dir(1000))
    elif name.startswith("claude:"):
        args.out_dir.mkdir(parents=True, exist_ok=True)
        chat = ClaudeChat(name.split(":", 1)[1], args.budget, args.out_dir / "claude-spend.jsonl")
        name = name.split(":", 1)[1]
    else:
        raise SystemExit(f"unknown system {name}")

    out = args.out_dir / name
    out.mkdir(parents=True, exist_ok=True)
    for conv in parse_range(args.conversations):
        path = out / f"conv{conv}.jsonl"
        done = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        if len(done) >= TURNS:
            continue
        chat.start(seed=1000 + conv)
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        with path.open("a") as fh:
            for turn in user_turns(script, conv):
                t = turn["turn"]
                if resend and t > 1 and (t - 1) % resend == 0:
                    messages.append({"role": "system", "content": persona})
                messages.append({"role": "user", "content": turn["user"]})
                if t <= len(done):
                    messages.append({"role": "assistant", "content": done[t - 1]["reply"]})
                    continue
                started = time.time()
                result = chat.reply(messages)
                messages.append({"role": "assistant", "content": result["reply"]})
                row = {"system": name, "conversation": conv, **turn, **result,
                       "seconds": round(time.time() - started, 1)}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(f"{name} conv{conv} turn {t} {turn['kind']} "
                      f"{row.get('context_tokens', '')} {row['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
