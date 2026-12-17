# Does delegating tool strategy improve a coding agent?

The unit of comparison is a three-episode sequence. The library persists
across t05, t06 and t07 within an arm. Generate the tasks once, then run
all arms serially with the same verifier, action limits, seven available
tools and coding model. Each arm gets its own empty library, workspace,
snapshots and trace files. The first arm rotates with the seed.

| Arm | Who selects the strategy? | Who writes and executes code? |
| --- | --- | --- |
| `generator` | The coding model in a separate, constrained choice turn | The coding agent |
| `drex` | Drex Max v2 via LiteLLM and Nace, simulated by default | The same coding agent |
| `heuristic` | Reuse a verified tool tagged graph, connectivity or connected. Otherwise write a tool if another task remains, or solve inline. | The same coding agent |

The generator arm controls for the explicit strategy step. It adds one
choice call per episode compared with an unconstrained agent. The rule
requires no model call. Selection happens once per episode before coding.
The two model selectors receive the same objective, options and state
fields. The state includes public instructions, problem data, remaining
episode count and available tool descriptions. Each arm's own decisions
can change its state in later episodes. Hidden verifier results stay out
of the prompt.

Every coding turn uses the same agent interface. The prompt includes the
assigned strategy and omits who chose it. The agent can deviate. The
harness keeps every valid episode in its assigned arm and records
`strategy_followed` as an observable proxy.

| Choice | Observable evidence |
| --- | --- |
| `inline` | No registration attempts or detected imports of prior tools |
| `write_new` | A tool with a new name registered successfully with passing tests |
| `reuse` | At least one detected prior tool import and no registration attempts |

Reuse is omitted from the menu if the library is empty. Import detection
does not prove a helper executed. Registration does not establish that
the agent used its new tool locally. The library's optional embedding
backend is disabled for this experiment. Confidence checkpoints are off.

## Offline check

The CLI defaults to Docker and simulated responses. Build the image as
described in the README. Use a new output directory each time.

```bash
python3 -m toolsmithbench.cli compare-strategies --profile constrained --seed 2026 \
  --output-dir results/three-way/constrained-2026
```

Without Docker, the ordinary test suite runs only trusted scripted fixtures.

```bash
python3 -m pytest -q --strict-config
```

The scripted generator solves the public SAT problem locally. It writes a
checker inline, registers it for future use, or imports the saved checker
according to the assignment. These are real file operations, registration
tests, Python imports, shell commands and verifier checks. The simulated
generator selects inline at each task. Simulated Drex selects write, inline,
then reuse when available. These choices exercise different paths.
There are no model accuracy, inference speed or cost conclusions to draw
from this simulation.

## Optional local coding model

A real coding model requires Docker and a separately operated local
inference server. The host adapter supports the chat completions interface
at `http://127.0.0.1:8080/v1/chat/completions`. Select the locally loaded
model with `--local-model NAME`. Change the port with `--local-port`.
Use a server that runs inference on-device with no remote forwarding or
paid fallback. The harness fixes the destination to loopback, ignores
environment proxies, sends no API keys and refuses redirects. It cannot
control how another process serves the request.

The server must support function calls, JSON-encoded arguments, token usage
and plain-text answers for strategy selection. The selector accepts an
available key either as bare text or as an exact JSON string. Prose and
multiple choices fail validation. Requests use temperature
zero with a 32-token choice limit and a default 4,096-token coding limit per turn.
Optional `--coding-budget N` gives each episode the same total coding
output allowance and caps each turn at the smaller of 2,048 and the
remaining allowance. Selection tokens count in local usage separately.
If a response hits the length limit or contains malformed tool JSON, the
runner executes none of its calls, records the usage and gives feedback
on the next turn if budget remains. Budget exhaustion ends the episode
with a verifier check and the `coding_budget_exhausted` flag. The existing
`step_limit` action covers both kinds of limit. Check the flag before
attributing an early stop to the step count.
The host runs inference. Agent commands and verification run inside
the sandbox. A malformed choice or provider error stops the comparison.
A local request has a five-second connect timeout and a ten-minute
read timeout to accommodate long code generations. No automatic retry
or provider fallback occurs.

A local model alone keeps the Drex arm simulated. To use the Nace service,
the comparison additionally requires the pinned `.[drex]` extra, a host
`NACE_API_KEY`, `--allow-nace`, `--max-requests 3`, a sufficient `--max-cost`,
and terminal confirmation of `APPROVE NACE`. The [pilot's Nace spending
controls](DREX_PILOT.md#provider-boundary) apply. Nace receives public task
data and tool metadata, including model-authored descriptions. Its dollar
check is an estimate at the published rate. Local inference cost and
electricity are excluded. No OpenRouter credentials are needed.

### Apple Silicon smoke run with Colima and llama.cpp

After installing Docker CLI, Colima and llama.cpp, start the Colima Docker
engine and build the sandbox image. Keep the model on the Mac. The example
assumes a verified [Qwen3.5-9B Q4_K_M GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5)
in the local model cache. Its SHA-256 is
`03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`.

```bash
colima start --runtime docker --cpu 2 --memory 2 --disk 24 --vm-type vz
docker --context colima build -t toolsmith-local .
llama-server -m "$HOME/.cache/llama.cpp/Qwen3.5-9B-Q4_K_M.gguf" \
  --alias qwen3.5-9b --host 127.0.0.1 --port 18392 --offline --no-mmproj \
  --no-webui --no-slots --jinja --reasoning off --parallel 1 \
  --ctx-size 32768 --cache-ram 0 --perf --repeat-penalty 1.05 --repeat-last-n 128
```

Run from the checkout in a second terminal. Colima shares the home
directory by default. Place temporary workspaces there so Docker can
bind-mount them. Pick a fresh output path.

```bash
mkdir -p "$HOME/.cache/toolsmithbench/tmp"
env -u NACE_API_KEY -u OPENROUTER_API_KEY -u TOOLSMITH_UNSAFE_LOCAL \
  -u DOCKER_HOST -u TOOLSMITH_DOCKER_IMAGE DOCKER_CONTEXT=colima \
  TMPDIR="$HOME/.cache/toolsmithbench/tmp" HF_HUB_OFFLINE=1 \
  python3 -m toolsmithbench.cli compare-strategies --local-model qwen3.5-9b \
  --local-port 18392 --seed 2026 --profile standard --coding-budget 3072 \
  --output-dir results/local-qwen-demo
```

Stop the server with Ctrl-C after the run to release model memory.

## Interpretation

`comparison.md` summarizes each arm. `comparison.json` includes per-task
scores, choices, state hashes, available options, probabilities when
provided, estimated API costs, token counts, decision latency and total
sequence time. The existing score's `wall_time_seconds` covers the coding
loop. The comparison uses a monotonic clock for `elapsed_seconds` for
a complete episode and `totals.wall_seconds`
for the whole sequence including selection, workspace setup, verification
and teardown. Shared instance generation and SDK initialization are outside
the timing window. If the system clock inside a trace advances by over a
second more than the enclosing episode timer, `timing_warnings` flags the
episode. Keep the verifier outcomes and exclude the run from speed
comparisons. Combined token totals are unavailable when responses
are simulated. With a local model, `local_calls` stores usage counters and
timings for each request. The `local_*` totals include any choices made by
the coding model. They exclude simulated or external selector calls.
Prompt counts are logical input tokens, which can include cached prefixes.

[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
reports prompt processing and token generation separately. Decode time
includes code, tool arguments and other output. The harness does not infer
thinking time from it. Missing server timings or reasoning counts remain
unavailable, and reasoning tokens are never added twice to output counts.
A simulated selector incurs no remote inference delay or API charge.
Its apparent savings omit the overhead that real decisions would add.

Request counts include simulated calls. The JSON records each comparison
arm's difference from the generator baseline in `deltas_vs_generator`.

An interrupted or invalid comparison has no usable paired result. Check the
per-arm traces for completed activity. If a Nace request failed, check for
a possible charge before authorizing another attempt. Each completed
comparison is one matched observation. Repeat across seeds and both
profiles with fresh output directories. Analyze uncertainty across whole
sequences because the three tasks share library history. The existing
library-on versus library-off report answers a separate question.

Only the [finite pilot](DREX_PILOT.md) can enumerate all legal continuations.
The three arms can reach different states. Estimating regret at a decision
would require branching from that same state and evaluating alternative
actions with a common continuation policy.
