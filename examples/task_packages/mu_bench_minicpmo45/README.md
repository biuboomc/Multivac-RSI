# μ-Bench · data → MiniCPM-o 4.5 weights

This package targets the current `multivac_rsi` configured-task interfaces. The research Agent
creates data, requests training, evaluates a trained checkpoint, reads aggregate
feedback and chooses its next experiment and final candidate. An upper Agent
improves that research Agent's harness at evaluation boundaries.

## Four requested configurations

All four have **two Agents in total: L0 + L1**. Both are free Agent sessions;
no OPRO/GEPA or Host experiment planner is selected. Each row uses the same
Driver/Harness pair at both levels. The target model is always MiniCPM-o 4.5.

| Run configuration | Driver | Harness |
| --- | --- | --- |
| `mu_bench_minicpmo45_l2_deepseek_dsh` | `deepseek-v4.1-flash-1017` | dsh |
| `mu_bench_minicpmo45_l2_gemini_opencode` | `gemini-4-carbon-official` | opencode |
| `mu_bench_minicpmo45_l2_gpt_codex` | `gpt-6.2-sol` | codex |
| `mu_bench_minicpmo45_l2_claude_code` | `claude-sonnet-5-5-official` | claude-code |

`mu_bench_minicpmo45_base.json` is the shared L0 definition, not a fifth requested
comparison arm. `eval/experiment_matrix.json` also records the three deferred
cyber-environment arms. Their implementation is postponed by the user until
access to the fork's external `propentbench-1` source is available.

## Task and measurement

Pinned benchmark: <https://github.com/lqh1106/mu-bench/tree/920cb49d016aca727f4c6fe24fe17f82a8bcdf99>.
Upstream benchmark code/cases use Apache-2.0; third-party voice assets and model
weights retain their own licenses. This package does not redistribute the audio or weights.
Target: `OpenBMB/MiniCPM-o-4_5`, materialized locally with a deployment-provided
SHA256. Model Python support and the reference voice must be present.

Both audio tracks are included; **no text diagnostic score substitutes for voice**.
The 100 scenarios/800 variants are split by scenario, all eight variants together.
Every scenario's eight variants belong to one audio track (49 scenarios are
tool-free, 51 tool-augmented), so each track's size is a multiple of eight.
Within a track the scenarios are taken one domain at a time, ordered inside a
domain by SHA256 of `mu-bench:23:<scenario>`: the first six scenarios of each
track are the development set, the next thirteen the gate, the rest unseen.
Revised 2026-11-25 on the user's instruction -- about fifty cases per track for
development, about a hundred for the gate, and the final arms on every case --
which is why the per-track sizes are 48 and 104 rather than 50 and 100. This is
an authored RSI split, not a claimed official train/test split.

| Split | Tool-Free | Tool-Augmented | Total | Visibility/use |
| --- | ---: | ---: | ---: | --- |
| dev | 48 | 48 | 96 | Agent-visible, data design; 6 domains per track |
| validation | 104 | 104 | 208 | Fixed aggregate feedback during iteration; 13 domains per track |
| unseen | 240 | 256 | 496 | Never shown to the Agent, never scored during iteration |
| all | 392 | 408 | 800 | The final arms: every case, with the unseen group reported beside the total |

`prepare_source.py` builds `eval/catalog.json` from canonical Git blobs, so
Windows line-ending conversion cannot silently change the source fingerprints.
Do not mix variants of one scenario across splits. The main score is micro-mean
Task Success over the split; TF/TA TS and ATC are reported separately. A gate
score and a final score are not a paired improvement: the gate is 208 cases of
13 domains per track and the final is all 800. The final arms are paired with
each other -- every arm scores the same 800 cases -- and of those, 288 are cases
the Agent saw (dev) or that chose its submission (validation), so the `unseen.*`
metric group is the one no exposure reaches and both numbers are reported. One repeat is the template default, not evidence of a
statistically reliable gain; increase `final.repeats` for a substantive comparison.

## Native tool interface: an explicit adaptation

Upstream MiniCPM-o supports native Tool-Free audio. Tool-Augmented explicitly
refuses its no-tool native interface. This package therefore provides the
`minicpmo-native-text-tool-v1` interface in `adapters/native_tools.py`. Steps 1,
2 and 4 below are the Agent's since 2026-11-25 -- the user opened the harness
because a model that cannot be told about tools in a form it understands cannot
use them -- and the Agent may change them only by submitting
`harness/tool_protocol.py` beside its weights, three pure functions of the
public conversation whose interface, bounds and isolation are frozen in
[agent_tool_protocol.md](agent_tool_protocol.md). Steps 3 and 5,
the session, the pacing, the audio and the scoring are fixed. The default
implementation in `adapters/tool_protocol_default.py` is what the original arm
runs, through the same loader and the same side process:

1. Deliver only the benchmark's public tool contract and authored initial context.
2. Parse complete `[[tool_call]]{"name":...,"arguments":...}[[/tool_call]]` frames
   from **MiniCPM-o's own generated text stream**, including across chunks.
3. Send calls unchanged to the official caller-ID/authorization/virtual-tool engine.
4. Feed its public results back into the same persistent native session through
   acknowledged `append_context`; no reset or additional LLM planner occurs.
5. Preserve actual audio and ASR as speech evidence. Generated text is diagnostic;
   even a spoken tool frame is not replaced by fabricated clean speech.

The delimiters are ordinary text. The upstream duplex decoder uses
`skip_special_tokens=True`, so a protocol depending on tokenizer-special markers
could disappear before reaching the tool parser.

The three functions run in a side process that receives the public system
prompt, the tool schemas, the model's own output text and the environment's real
tool results, and nothing else: no case, no goal, no expected action, no score.
Measured, not asserted, and measured from inside the side process itself -- it
reads one real file under each denied root, lists those roots and reads its
parent's environment before any candidate call, and gets `EACCES` for all of
them with the cover in force and the contents without it. The cover is a
Landlock domain built by the platform's own trusted launcher, which needs no
privilege, plus `prctl(PR_SET_DUMPABLE, 0)` for the parent's environment; a
host that cannot confine a child refuses the evaluation unless the run declares
`require_side_process_cover: false`, which the evaluator fingerprint carries. A module that fails at run time costs
its case the score and keeps it in the denominator; a track in which every case
fails that way is reported as a failed evaluation, not as a zero.

`adapters/overlay.py` applies exact source-checked changes to a per-evaluation copy
of the pinned upstream transport. It also lets the existing speech router use a
separate ASR credential. Judges, cases, authorization and business-state scoring
are unchanged. Before/after hashes are retained in `protocol_receipt.json`.
TF uses native default instructions; TA uses the fixed adapted contract for both
pristine and trained weights. TA results must be labelled as this adapted track,
not as verified upstream-native MiniCPM tool support. GPU behavior and the learned
model's willingness to emit these frames still require a real pilot.

## Training and boundaries

The example uses the registered `python_method` training service. `baseline/`
contains a small editable starting method and two independently authored format
examples, **not a meaningful training corpus**. `baseline/run.py` performs real
LoRA SFT of the target's LLM backbone from text dialogues, then merges and exports
a full MiniCPM-o checkpoint. Audio/vision modules are preserved; this starter does
not train audio encoders/decoders. The Agent can replace the method bundle with
an audio/multimodal method under the same model/output/resource contract.

Training inputs, recipe, job identity and weights handoff use the existing platform
service. Only its GPU-produced candidates and the Host-bound pristine reference
are accepted. Held-out IDs, scenario IDs and case-file hashes are registered with
the platform's training-data guard; this detects those fingerprints, not semantic
paraphrases. The Agent receives only dev cases. The evaluator reconstructs model
code/configuration from the pinned base and accepts only safe tensor shards from
the candidate, preventing a submitted Python loader from replacing the judge.

## Deployment inputs (no installation or launch is part of package validation)

Copy and complete `examples/sites/example.json` outside version control. Required
`values` begin with `mu_`: source checkout, target checkpoint/hash, digest-pinned
train/eval images, interpreters, installed dependency versions, image source root,
TTS discovery path, ASR URL and simulator/judge model. Driver aliases are exactly
the requested names; API availability and actual upstream limits are not verified
by a configuration check. Template output ceilings are configurable declarations.

* Training image: CUDA/PyTorch, Transformers with MiniCPM-o 4.5 remote-code support,
  PEFT and the model's audio/vision dependencies. The `dependencies` fields must
  match installed versions; the supplied site versions are examples, not a tested
  compatibility matrix. Use `baseline/run.py` in this image for the initial method.
* Evaluation image: Linux, Python 3.10–3.12, full pinned μ-Bench source including
  voice recordings, its runner dependencies, ffmpeg/libsndfile; a separate native
  MiniCPM interpreter with its dependencies. The source must be a clean pinned Git
  checkout at `mu_image_source`. Platform transport copies the task adapter and
  candidate/base weights into the HEVAL lease.
* TTS and ASR: prepared services with the official voice catalog/bindings. The Host
  reads TTS discovery; temporary key files are created only in the evaluation
  lease and removed on normal/error completion. Hard worker termination relies on
  lease destruction. Upstream also creates temporary private.env/private_text.json.
* `credential_files`: `RSI_DRIVER_KEY` for models, `RSI_MUBENCH_TTS_TOKEN` and
  `RSI_MUBENCH_ASR_TOKEN` for speech. Values never enter committed configuration.
  Simulator/judge calls go through the Host's metered model proxy. External TTS/ASR
  compute is **not** included in platform GPU accounting; training and target
  serving share the platform's lease budget and ledger.

The shared site template lists the one model credential. Add the speech service
credentials to your **local** profile when deploying this task:

```json
{"credential_files": {
  "RSI_DRIVER_KEY": "~/.config/multivac-rsi/driver_key",
  "RSI_MUBENCH_TTS_TOKEN": "~/.config/multivac-rsi/mu_tts_key",
  "RSI_MUBENCH_ASR_TOKEN": "~/.config/multivac-rsi/mu_asr_key"
}}
```

Readiness queue timeout is 48 hours; training execution timeout is 2 hours. These
are separate settings. The long multi-case evaluation timeout is also explicit.

Configuration-only check (does not request a worker or call a model):

```bash
PYTHONPATH=src python -m multivac_rsi.snapshot_metadata
PYTHONPATH=src python scripts/launch_example.py mu_bench_minicpmo45_l2_deepseek_dsh CHECK_ID --check-only
```

Do not start this comparison until images, voice assets, speech endpoints and the
model route have been validated. Package tests use synthetic protocol fixtures;
they do not establish real training convergence, GPU compatibility or score gains.
