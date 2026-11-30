# Image input to the driver model

How an image in the Agent's workspace reaches the model, and how it is metered.
Image observations themselves (sources, channels, roles, visibility, sealing,
the capability preflight) are the [observation module](OBSERVATION.md),
`src/multivac_rsi/observation/`; this page is the half after staging.

## Layers

| Layer | Piece | Where |
|---|---|---|
| platform | the driver declares `image_input: true` (a fact about the configured model) | `agent.driver`, `AgentDriverSpec.image_input`; exported to harnesses as `RSI_AGENT_IMAGE_INPUT=1` |
| platform | the request bound admits inline images on all three protocols and charges a declared per-image cost | `declared-api-limits` option `image_tokens_per_image` |
| plugin | each engine adapter that has an image tool switches it on from the declaration, never from a model name | `image_file_tool` on the adapter class, `image_input_enabled()` |
| config | presets set both halves together | `examples/config_fragments/agent_image_input_claude.json` |

A driver that declares `image_input` without a bound that declares
`image_tokens_per_image` is refused when the bound is created.

## What the bound admits

Inline base64 PNG, JPEG or WebP only, at most 10 MiB decoded per image, and the
image's own signature must agree with its declared media type. Remote URLs and
provider file ids are refused: the provider would fetch something the bound
never saw. A refusal names the check that failed and, for a media type outside
the three, the type the request claimed (`media type image/gif is not png, jpeg
or webp`) -- never any of the image's content.

WebP is admitted since 2026-11-30. DSH's `read_image` sends every image it reads
as WebP, re-encoding the PNG it was given, and the pKa smoke
`pkasmoke07-20261129b` lost all 16 evaluated sessions to the PNG/JPEG-only set
while the managed Driver's reviewed bound (`vllm-reviewed-context`), which #8
used, admitted it all along. The per-image charge does not depend on the
format, so the metering is unchanged.

An animated WebP (`VP8X` with the animation flag) is refused under the same
signature check: the per-image ceiling covers one frame.

| Protocol | Admitted shape | Also inside |
|---|---|---|
| chat completions | `{"type":"image_url","image_url":{"url":"data:image/png;base64,...","detail"?}}` | any message, incl. `tool` messages |
| Messages | `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."},"cache_control"?}` | `tool_result.content`; never `system` |
| Responses | `{"type":"input_image","image_url":"data:image/png;base64,...","detail"?}` | `message.content`, `function_call_output.output`, `custom_tool_call_output.output` |

## Per-image cost

    charged = len(request bytes) - sum(base64 characters of each image)
              + images_in_this_request * image_tokens_per_image
              + template_tokens + message_tokens * messages + output allowance

The count is per request: an image still in the history is resent and charged
again on every request that carries it. Removing the base64 characters can only
under-subtract (a JSON escape such as `\/` makes the payload longer than the
string), so the remaining byte count stays an upper bound on the text tokens.

Without `image_tokens_per_image`, chat images keep the old charge (their encoded
bytes: a valid but loose bound, about 240k tokens for one 180 KB spectrum) and
Messages/Responses images are refused, so existing configurations behave as before.

### Why the declared ceiling is an upper bound

A provider resizes an image down to its maximum input resolution before
tokenizing it and never charges more than the formula gives at that resolution.
So the formula evaluated at the maximum resolution bounds every image, whatever
its size. The ceiling is declared per driver because the maximum differs per model.

| Model family | Documented formula | Maximum | Ceiling to declare |
|---|---|---|---|
| Claude high-resolution tier (Opus 4.7 and later, Opus 5 / 5.5, Sonnet 5 / 5.5, Fable 5.x) | tokens ~ width x height / 750 after resizing | 2576 px long edge, ~3.75 MP, up to 4784 tokens per image | **5120** (3.75 MP / 750 = 5000, plus margin) |
| Claude earlier models (Opus 4.6, Sonnet 4.6 and before) | same | 1568 px long edge, ~1.15 MP, ~1600 tokens | 1600 or more |

Measured through the bound on 2026-11-14 (the site gateway `{site:llm_gateway}`, one real pKa
spectrum, Messages protocol):

| Image | Model | Provider `input_tokens` (image + ~30 text) | Old byte charge | New charge |
|---|---|---|---|---|
| 3570x2370 PNG, 224 KB request | claude-opus-5-5-official | 4803 | ~224 k | 6691 (incl. 1024 template, 200 output) |
| 1200x797 PNG, 75 KB request | claude-haiku-5-5-official | 1291 | ~75 k | 6692 |

For another vision family (GPT, Gemini, Qwen-VL ...), take the provider's own
documented per-image maximum for that model and declare it in a fragment of its
own; do not reuse the Claude number. A model whose maximum is not documented
should not declare `image_input`.

## Engines

| Engine | Image tool | Switched on by | Protocol | How the image reaches the model |
|---|---|---|---|---|
| claude-code | `Read` | always present; reaches the model once the bound admits Messages images | Messages | `image` block inside the `tool_result` |
| codex | `view_image` | `view_image` no longer in `[features]` disabled list | Responses | `input_image` inside `function_call_output.output` |
| opencode | `read` | provider model `modalities.input: ["text","image"]` | chat completions | `image_url` part in a following `user` message |
| pi | `read` | `models.json` model `input: ["text","image"]`, and `images.autoResize: false` in Pi's `settings.json` (below) | chat completions | `image_url` part in a following `user` message |
| dsh | `read_image` | the compatible provider patch declares the model `input: ["text","image"]`; a driver that declares image input always takes that patch. Removed by `RSI_DSH_FILE_TOOLS=shell`; under the lease boundary only `shell_with_read` delivers it (below) | chat completions | `image_url` part in a following `user` message |

Every engine was run end to end on 2026-11-15: Host budgeted proxy with this
bound (`image_tokens_per_image` 5120), a stage whose one declared channel held
two 640x200 PNGs each showing a random code, and a prompt that names the
engine's image tool and asks for both codes. The proxy saw the image blocks
above, the bound admitted every request, and the model read both codes:

| Engine | Model | Image blocks seen by the proxy | Codes read |
|---|---|---|---|
| claude-code | claude-haiku-5-5-official | 2 in one request | yes |
| codex | gpt-6.1-sol | 1, then 2 (history) | yes |
| opencode | gpt-6.1-sol | 1, then 2 | yes |
| pi | gpt-6.1-sol, gpt-5.4-mini-azure | 1, then 2 | yes |
| dsh | gpt-6.1-sol | 1, then 2 | yes |

Two engine-specific fixes came out of it:

- **pi** resizes every image it reads with Photon (`@silvia-odwyer/photon-node`,
  a WASM module loaded at run time from outside its bundle). The vendored Pi
  0.85.1 carries only its `@earendil-works` modules, in the runner image too,
  so the resize returns nothing and `read` replaces each image with "Image
  omitted: could not be resized below the inline image size limit". The
  adapter turns `images.autoResize` off for a driver that declares image input,
  so Pi sends the file as it is; the bound still refuses an image over 10 MiB.
  Vendoring Photon into the image would restore Pi's own downsizing.
- **dsh** has `read_image` (DSH SDK 0.1.5rc1); it refuses with "model does not
  declare image input" unless the provider's model says so, which only the
  compatible provider patch can.

### DSH under the lease boundary

The rjob lease boundary (`multivac_rsi.compute.process_boundary`) runs on Landlock ABI 1, which refuses every
link or rename into another directory (EXDEV). DSH 0.1.5rc1 publishes by exactly that: `write`/`edit`
from a sibling temp directory, and `read_image` by staging the image in `DSH_HOME/attachments/v1/tmp/`
and hard-linking it to `attachments/v1/objects/<aa>/<sha256>`. `RSI_DSH_FILE_TOOLS` selects the composition:

| `RSI_DSH_FILE_TOOLS` | Tools the model gets | Under ABI 1 | Off the boundary |
|---|---|---|---|
| `native` (default) | read, read_image, write, edit | `read_image`: "Unable to persist attachment"; `write`: EXDEV. **No image reaches the model** | everything works |
| `shell` | none of the four (`tool-fs` disabled) | works; no image tool, so the preflight refuses any image channel for that role | same |
| `shell_with_read` | read, read_image; write/edit removed from every agent's list and denied if called | `read_image` works: an `image_url` part reaches the model; files are written with bash | same |

`shell_with_read` keeps `tool-fs`, and a small platform plugin (`runner/dsh_file_tools.mjs`, loaded as a
checksummed runtime patch) restricts `write`/`edit` per agent with DSH's own `tools.restrict`, adds a
deny guard for them, and turns each `objects/<aa>` shard of the attachment store into a symlink to
`../tmp`, so the store's hard link stays within one directory. It changes no permission and no tool's
behaviour. It depends on the store layout of the DSH runtime it was verified on (0.1.5rc1). Before
touching the store it checks the installed `deepseek-harness-runtime-bin` version, that the store puts
an image at `<root>/objects/<aa>/<sha256>`, and that no `objects/<aa>` already exists as a folder
holding objects or as another link (an empty folder, which a failed native publish leaves, is replaced).
If any check fails it changes nothing and denies `read_image` with a message saying which check failed
and naming `scripts/probe_dsh_read_image_boundary.py`; writes stay restricted either way. A DSH upgrade
must re-run that probe and update `VERIFIED_RUNTIME` in the module.

Measured 2026-11-17 in one rjob CPU lease (kernel 5.15, Landlock ABI 1, no-new-privs), the
agent-runner image's DSH, a scripted loopback stub as the model:

| Mode | Tools in the request | `read_image` result | Image part in the next request | `write` |
|---|---|---|---|---|
| native | 23, incl. read/read_image/write/edit | "Unable to persist attachment" | no | EXDEV |
| shell | 19, none of the four | unknown tool | no | unknown tool |
| shell_with_read | 21, read and read_image, no write/edit | image envelope | `data:image/png;base64,...` in a `user` message | denied: use bash |

The same lease showed the kernel fact directly: a hard link in the same directory succeeded, one into
another directory failed with EXDEV, and one through a symlinked directory succeeded.

**Beside the standing tool policy.** The configured Agent also runs `RSI_DSH_ESCALATION_FIELDS=disabled`,
whose policy (`runner/dsh_tool_capabilities.mjs`) re-registers each tool with escalation fields (`bash`,
`write`, `edit`) in the agent's own scope. DSH keeps a scoped registration visible through any
`tools.restrict` mask, so in `aisle-pka-smoke-20261117c` the Agent was offered 23 tools, `write` and `edit`
among them, and only the guard refused its one `write`. The standing patch now carries the tools the file
mode withholds (`withheld: ["edit", "write"]` for `shell_with_read`) and never re-registers them, which
holds in either plugin order; the file policy warns if a writer is still visible after it restricts.
Measured outside a lease with DSH 0.1.5rc1 and the Agent-like probe (`--escalation-fields disabled`):
23 tools before, 21 after, `read_image` and `bash` working in every turn.

**The store's home.** DSH sets its attachment store's home to mode 0700 the first time it stores an
image, and by default that home is `DSH_HOME`, the harness profile. On a lease the host creates the
profile, so it belongs to the host uid, while the boundary runs the Agent as root with no capabilities.
The first real run (`aisle-pka-smoke-20261117b`) lost its session that way: the first `read_image` made
the profile 0700, the next session append failed with EACCES, and the native trace could not be
exported. `shell_with_read` therefore points `attachment-local` at `<profile>/multivac-rsi-attachments`, which
the session's own process creates, and the policy module refuses `read_image` (changing nothing) if
another uid owns the store's home. `native` mode still keeps the store in the profile, so a `native`
session under the boundary that receives an image loses its profile the same way.

Measured 2026-11-17 in one rjob CPU lease (kernel 5.15, Landlock ABI 1, no-new-privs, no effective
capabilities, uid 0), on a profile the host created (host uid, 0777): one `shell_with_read` session of
three turns, each `read_image` on a PNG and then `bash`, then the platform's native trace export
(`probe_dsh_read_image_boundary.py --agent-like --before <ref>`):

| Store home | Turn 1 | Turns 2-3 | Profile after | Native trace export |
|---|---|---|---|---|
| the profile (before) | EACCES opening `session.v3.jsonl.zstd` | fail (profile unreadable) | 0700 | PermissionError |
| `<profile>/multivac-rsi-attachments` | ok, image part sent | ok; 5 and 8 image parts (history) | 0777, unchanged | ok, 2 files |

### Which models a chat-completions engine can use on the site gateway

On `{site:llm_gateway}` the `-official` and `-awsb` Claude channels refuse any
chat-completions request that has a `system` message (`400
invalid_request_format`, a plain one-line request, no images, no tools), so
this is the gateway's, not an adapter's message shape. The unsuffixed Claude
channels (`claude-sonnet-5-5`, `claude-opus-4-6`, `claude-haiku-4-5`) accept a
system message but refuse the `tool` role ("Message role 'tool' is not
supported by this model"), so no tool-using engine can run on them either. pi,
opencode and dsh therefore need a non-Claude vision model there; claude-code
uses Messages and is unaffected.

This is a fact about one gateway, so the platform does not encode it: a site
declares it once as `driver_models` in its site profile (see
[observation: capability preflight](OBSERVATION.md#capability-preflight)), and a
launch of pi, opencode or dsh on such a model is then refused at
`--check-only` instead of failing on its first request.

Azure-hosted chat models (`*-azure`) open every stream with a content-filter
chunk whose `id` is `""`; the stream accounting now skips exactly that chunk
(no choices, no usage, `prompt_filter_results` present) instead of refusing
the response.

### Measured image cost, provider-reported (2026-11-15)

Input tokens with one image minus the same request without it:

| Model | Protocol | 640x200 PNG | 3570x2370 PNG |
|---|---|---|---|
| claude-haiku-5-5-official | Messages | 187 | 4763 |
| gpt-6.1-sol | chat completions and Responses | 850 | 850 |
| gpt-5.4-mini-azure | chat completions | 216 | 1085 |

The 5120 ceiling bounds every measurement here. For the GPT models it is a
measured, not a documented, maximum, so no GPT preset is shipped: a run that
declares `image_input` for one states its own ceiling.

A harness adapter's `start()` scrubs the cluster egress proxy from its own
process environment. In a worker that is intended; a local test that runs the
Host proxy in the same process as the adapter must restore it afterwards, or
the proxy's upstream connection times out.
