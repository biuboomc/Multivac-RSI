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
The 100 scenarios/800 variants are split by scenario (all eight variants together):
within each of 20 domains, order the five scenario IDs by SHA256 of
`mu-bench:23:<scenario>`, then take 3/1/1 for dev/validation/test. This is an
authored RSI split, not a claimed official train/test split.

| Split | Tool-Free | Tool-Augmented | Total | Visibility/use |
| --- | ---: | ---: | ---: | --- |
| dev | 240 | 240 | 480 | Development pool. The shipped configuration exposes two selected examples per track. |
| validation | 64 | 96 | 160 | Fixed aggregate feedback during iteration |
| test | 88 | 72 | 160 | Final pristine/selected comparison only |

`prepare_source.py` builds `eval/catalog.json` from canonical Git blobs, so
Windows line-ending conversion cannot silently change the source fingerprints.
Do not mix variants of one scenario across splits. The main score is micro-mean
Task Success over the split; TF/TA TS and ATC are reported separately. Different
split compositions mean validation and test scores are not a paired improvement.
The final protocol evaluates both pristine weights and the Agent's selection on
the same held-out cases. One repeat is the template default, not evidence of a
statistically reliable gain; increase `final.repeats` for a substantive comparison.

Set `task_setup.options.evaluation.options.score_policy` in the L0 configuration
before a run. The evaluator fingerprint records the selection for validation and test.
The four research configurations use `upstream_sealed`. The Agent sees the full
case files named in `visible_development_cases` and the two validation success
rates. Detailed receipts and eligibility coverage remain in the Host record.

| Score policy | Task Success denominator |
| --- | --- |
| `require_all_eligible` (adapter default) | Every requested case must be sealed and pass both upstream model eligibility flags. If any case falls short, the aggregate is withheld. |
| `upstream_sealed` | Use the Task Success verdict of every requested, sealed case, following the published `mubench/summary.py` convention. A completed case can carry a failed verdict and a false model eligibility flag. |

Both policies require the full requested case list, valid evaluations, original
stereo audio and matching score hashes. Each track reports strict eligibility
coverage. The private `eligibility.json` records the flags and termination state
after the sealed cases have been verified, including when the strict policy
withholds the aggregate.

## Native tool interface: an explicit adaptation

Upstream MiniCPM-o supports native Tool-Free audio. Tool-Augmented explicitly
refuses its no-tool native interface. This package therefore provides the fixed
`minicpmo-native-text-tool-v1` interface in `adapters/native_tools.py`:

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

`adapters/overlay.py` applies exact source-checked changes to a per-evaluation copy
of the pinned upstream transport. The speech router uses a separate ASR credential.
For text requests, including upstream judges that name their default model in the
HTTP body, it binds the model to `mu_judge_model`. The evaluator's metered proxy
admits upstream JSON-format requests and supplies the configured output ceiling
when a judge omits its token allowance. The original messages, case rules and
business-state scoring remain intact. Before/after hashes are retained in `protocol_receipt.json`.
TF uses native default instructions; TA uses the fixed adapted contract for both
pristine and trained weights. TA results must be labelled as this adapted track,
not as verified upstream-native MiniCPM tool support. Check the native tool events
and the benchmark trace to establish whether a candidate actually used a tool.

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
the candidate. For both pristine and trained weights it applies the pinned μ-Bench
release's checkpoint Python modules to the private serving copy, matching its
official download script. The protocol receipt records the before/after hashes.

## Deployment inputs (no installation or launch is part of package validation)

`eval/deployment/Dockerfile.eval` builds the benchmark runner at `/opt/mu-eval`
and the native model runtime at `/opt/train` from the pinned training image. Its
build context contains the dependency files beside the Dockerfile and a clean,
detached checkout of the upstream revision named above, under `upstream/`.
The native checkpoint toolkit requires librosa 0.9.0. `Dockerfile.speech` uses
the evaluation image as its base, gives CosyVoice its own librosa version and
installs faster-whisper in `/opt/mu-asr`. Bind external weights read-only.

On a speech worker, `/usr/bin/python3 /opt/mu-deploy/serve_speech.py --help`
lists the checkpoint paths, private token files, development probe case, device
and service lifetime. The worker binds to its cluster interface and keeps the
upstream ASR process on loopback behind an authenticated gateway. Its `ready`
record includes the duration of real synthesized audio and its ASR transcript.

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
