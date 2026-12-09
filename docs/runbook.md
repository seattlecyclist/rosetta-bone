# Runbook

Operational tasks for diagnosing and inspecting training runs.
Each entry: when to use it, the command, and what to look for in
the output.

---

## `train-inspect` — read a training log

**When to use:** after any `train` run, to check whether the run
converged, overfit, or underfit — without re-reading the raw
mlx-lm log by hand (or burning AI tokens parsing it every time).

Every `train` invocation tees mlx-lm's stdout to
`<adapter_dir>/train.log`. `train-inspect` parses that log and
renders a fixed report.

```sh
# Latest adapter (resolved through data/adapters/<run>/latest):
uv run rosetta-storyteller train-inspect

# Specific adapter by timestamp:
uv run rosetta-storyteller train-inspect --adapter 20260513T010203Z

# Arbitrary log file (e.g., from a workflow script that wrote
# its log somewhere other than the adapter dir):
uv run rosetta-storyteller train-inspect --log-file /tmp/v8.log
```

### What the report contains

```
TRAINING RUN  <log path>
  final iter:           <int>
  trained tokens:       <int>  (mlx-lm counter, all token types)
  peak memory:          <float> GB

THROUGHPUT
  iterations per second:  <median>  range <min>-<max>
  tokens per second:      <median>

TRAIN LOSS  (reported every 10 iters)
  first 10 reports avg:  <float>
  last  10 reports avg:  <float>
  min observed:          <float>  at iter <int>

VALIDATION LOSS  (reported every 200 iters)
  iter     1:  <float>
  iter   200:  <float>
  ...

VERDICT  <one-line heuristic>
```

Train and validation loss are summarized differently on purpose:
mlx-lm reports train loss every 10 iters but validation only every
200 iters, so first/last-10 averaging is meaningful for train but
not for validation. The validation series is shown in full.

The report uses **"validation loss"** throughout. mlx-lm itself
abbreviates to "Val loss" in its stdout; the analyzer translates.

### Verdict heuristics

| Condition                                                | Verdict                |
| -------------------------------------------------------- | ---------------------- |
| `last_train < 0.3` AND `last_val > min_val * 1.2`        | **deep memorization**  |
| `last_train > 0.7`                                       | **underfit**           |
| `last_val <= min_val * 1.05`                             | **healthy fit**        |
| anything else                                            | **mild overfit**       |

"Deep memorization" is the **desired** regime for stylistic-
character fine-tunes like the dog storyteller — we want the model
to over-memorize the prose pattern, not generalize. It would be
the **wrong** regime for a fact-injection fine-tune.

The same report is auto-printed at the end of every successful
`train` run, so usually you don't need to invoke `train-inspect`
manually — only when you want to revisit an old run.

## Remote training on fal (`--backend fal`)

The same `_train()` from `docker/runpod-trainer/train.py` runs as a fal
serverless app on an H100 (`docker/runpod-trainer/fal_app.py`). The
dataset and the adapter travel through fal's own file storage, so this
path needs **no R2 bucket, no trainer image and no Northflank or RunPod
account**: just a fal key and a Hugging Face token with Llama 3.1 access.
The returned PEFT adapter goes through the same mlx-lm converter.

### One-time setup

1. **Serverless access.** fal approves deploying your own apps per
   account. Check or request it at
   <https://fal.ai/dashboard/serverless-get-started>. Without it the
   deploy below fails.
2. **Key and client.** `export FAL_KEY=$(fai-key)` in each shell, and
   `uv sync --extra fal` for the Python client.
3. **HF token as a fal secret** (read by the app as `HF_TOKEN`):

   ```sh
   uvx --python 3.12 --from 'fal==1.86.0' fal secrets set HF_TOKEN=<token>
   ```

4. **Deploy the trainer app** (again after any change to `train.py` or
   `fal_app.py`):

   ```sh
   uvx --python 3.12 --from 'fal==1.86.0' fal deploy docker/runpod-trainer/fal_app.py::RbTrainer
   ```

   It prints the endpoint, `<fal-user>/rb-trainer`. Put it in
   `train.remote.fal.app_id`, or `export FAL_TRAINER_APP=<fal-user>/rb-trainer`.

### Runs

```sh
export FAL_KEY=$(fai-key) FAL_TRAINER_APP=<fal-user>/rb-trainer
uv run rosetta-storyteller train --backend fal --iters 20     # smoke test
uv run rosetta-storyteller train --backend fal --iters 2000
```

Log lines stream back prefixed `[fal]`. `metadata.json` records
`remote.backend = "fal"` and the fal request id as `pod_id`; `train.log`
and `trainer_info.json` (with the in-runner training seconds) land in the
adapter directory.

### Cost and limits

H100 list price $4.50/h, billed per second while the runner is up
(image build and pull are not billed). The app allows one runner, turns
off fal's automatic retries (a retry would bill a second run), keeps the
runner 30 s after the request, and stops any request at 2 h ($9). The
client cancels the request after `train.remote.fal.timeout_seconds`
(default 3600) or on Ctrl-C. The base model is cached on fal's `/data`
volume after the first run, so later runs skip the 16 GB download.
Uploaded corpus files get unguessable but public fal CDN URLs.

## Remote training on Northflank (default backend)

`train --remote` runs on Northflank unless `train.remote.backend` says
`runpod` or you pass `--backend runpod`. The trainer image, R2 bucket,
HF token and the PEFT → mlx-lm conversion are shared with the RunPod
path below; only the launcher differs. Northflank runs the image as a
GPU **job** (`rb-trainer`, created on first use) and each training
attempt is one **run** of it, billed per second.

### One-time setup

1. **Trainer image and R2 bucket and HF token:** steps 1, 2 and 4 of the
   RunPod setup below. If the GHCR package stays private, add GHCR
   credentials in Northflank (Team → Registries, a GitHub token with
   `read:packages`) and put their id in
   `train.remote.northflank.credentials`. Making the package public
   avoids this.
2. **Project.** Create a project in your *personal* Northflank account
   in a region that offers the GPU you want, and put its id in
   `train.remote.northflank.project_id`. GPU deployments need at least
   $50 of account credit.
3. **API token.** Use the personal account token (not the `frame` one).
   On the Mac, for each shell that trains:

   ```sh
   export NORTHFLANK_API_TOKEN=$(northflank-personal-key)
   ```

   The token needs Jobs create, run, read and abort on that project.
4. **GPU.** `gpu_type` is a Northflank id: `l4-24`, `a100-40`,
   `a100-80` (default), `h100-80`, `rtx_pro_6000-96`. The plan id
   (`nf-gpu-<type>-<count>g`) is derived from it; set `deployment_plan`
   only to override. Prices on 2026-12-09: L4 $0.80/h, A100 80GB
   $1.76/h, H100 $2.74/h.

### First run

```sh
export NORTHFLANK_API_TOKEN=$(northflank-personal-key)
uv run rosetta-storyteller train --remote --iters 50   # cheap smoke test
uv run rosetta-storyteller train --remote --iters 1000
```

`metadata.json` records `remote.backend` and the run id as `pod_id`.

### Operator answers (Northflank)

**A run is stuck.** The orchestrator aborts the run on timeout or on
Ctrl-C. The job also has `activeDeadlineSeconds` = `pod_timeout_seconds`,
and the in-image watchdog stops training a minute earlier. To abort by
hand: `northflank-api -p /v1/projects/<project>/jobs/rb-trainer/runs/<run> -X DELETE`.

**Logs.** Northflank's dashboard shows the run's container logs; the
in-image `train.log` is also copied back into the adapter dir.

**No exit code.** Northflank reports SUCCESS or FAILED per run, not a
container exit code, so a failed run is reported as exit code 1.

## Remote training (RunPod)

### One-time setup

1. **Container image.** Build and push the trainer image:

   ```sh
   TAG=$(date -u +%Y.%m.%d)
   docker build --build-arg IMAGE_TAG=$TAG \
       -t ghcr.io/seattlecyclist/rosetta-bone-trainer:$TAG \
       docker/runpod-trainer
   docker push ghcr.io/seattlecyclist/rosetta-bone-trainer:$TAG
   ```

   Update `train.remote.image` in `config/default.toml` to the new tag.

2. **R2 bucket.** Create a bucket (one is enough — `datasets/` and
   `adapters/` are sibling prefixes). Generate an API token with
   *Object Read & Write* scope. Put the keys in `.env`.

3. **RunPod API key.** [RunPod settings →
   API Keys](https://www.runpod.io/console/user/settings). Put in
   `.env` as `RUNPOD_API_KEY`.

4. **HF token.** Llama-3.1-8B is gated; the pod needs `HF_TOKEN`
   to download it. Already in `.env.example`.

### Operator answers

**I cancelled mid-run, now what?** The pod self-terminates on the
watchdog (default 29 min). Storage is content-addressed by
`(train_sha + valid_sha + base_model + hyperparams)`, so re-running
`train --remote` with the same inputs is safe: if the previous run
finished, you get a free download; if it didn't, you get a fresh pod.

**I want to force a re-train of an existing key.** Either change a
hyperparameter (any change re-keys), or delete the prefix manually:
`aws s3 rm --recursive s3://rosetta-bone/adapters/<key>/ --endpoint-url=...`.

**A pod is stuck and burning money.** `runpod.terminate_pod(pod_id)`
in a quick Python REPL, or use the RunPod console. The pod id is
in `metadata.json` of the in-flight versioned adapter dir (it's
written only on success, so a stuck run won't have one yet —
check the RunPod dashboard).

**The conversion step failed but training succeeded.** The PEFT
adapter is safe in R2 under `adapters/<key>/peft/`. Re-running the
same `train --remote` invocation short-circuits past training and
retries only the convert step.

**Rotate R2 keys.** Generate new tokens in the Cloudflare dashboard,
update `.env`, revoke the old token. No code change needed; the
client reads from env on every invocation.

**Bumping the trainer image.** Bump the CalVer tag, build + push,
update `train.remote.image`, and add a line to `docs/pilot-history.md`
noting which image produced which adapter version. The image tag is
also baked into `trainer_info.json` inside the produced adapter.
