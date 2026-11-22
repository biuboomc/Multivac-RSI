"""Which upstream libraries a configuration may name, and how far each is proven.

The platform installs no library. A run selects a training, inference or
evaluation adapter, and a Host-side step installs that adapter's dependencies
into its own pinned image (``docs/FRAMEWORK_IMAGE_PREPARATION.md``). So this is
not an inventory of what is installed anywhere: it is the list of what a
configuration may ask for, each with one honest status.

Being tested is the point of it. The eval-only table this replaces was read by
nothing, and two of its entry points had come to name modules that do not
exist -- ``score_backends.rsibench_gpqa_heval`` and
``score_backends.posttrain_aime`` -- with nobody finding out.
``tests/test_library_catalog.py`` resolves the entry point of everything that
claims code, and holds this list and ``docs/LIBRARY_SUPPORT.md`` to the same
contents, so a claim here costs something.
"""
from __future__ import annotations

from dataclasses import dataclass

#: Which contract an entry serves. ``perf`` measures a serving deployment
#: rather than scoring a candidate; ``base`` is a dependency that lives inside
#: a prepared image, named here because a run config pins its version. Those
#: two sentences were already the answer to a question the catalog was later
#: asked anyway -- whether the seven ``perf`` and ``base`` rows with no
#: entrypoint are missing adapters -- so ``DRIVEN_ROLES`` and
#: ``UNDRIVEN_ROLES`` below now say it where a reader cannot miss it, with what
#: it rests on.
#:
#: ``algorithm`` is the contract the first five could not express. A framework
#: that supplies *improvement algorithms* -- what to try next, how to judge it,
#: what to keep -- trains nothing and serves nothing, so an entry for one had to
#: be filed as a trainer or left out, and the two frameworks this effort
#: actually adapted were left out. An algorithm entry's code is a set of loop
#: operators a run configuration names at a position
#: (``multivac_rsi.loop_structure``), not an adapter the platform selects by role.
ROLES = ("train", "infer", "eval", "perf", "base", "algorithm")

#: How far a library has been taken, least proven first.
#:
#: ``descriptor_only``     named here, nothing built.
#: ``library_locked``      a hash-complete offline lock installs it into the
#:                         digest-pinned base, and it produced a real result
#:                         from there; no image, no platform adapter.
#: ``image_prepared``      a pinned image carries it, probed by the preparation
#:                         receipt; no platform adapter yet.
#: ``adapter_unverified``  adapter code exists, never run against a real model.
#: ``smoke_verified``      ran once end to end against a real model.
#: ``implemented``         wired, used by a run, covered by tests.
STATUSES = ("descriptor_only", "library_locked", "image_prepared", "adapter_unverified",
            "smoke_verified", "implemented")

#: Roles whose rows the platform *drives*: a run configuration names the row's
#: ``entrypoint`` and the platform calls the code behind it, so on one of these
#: an empty entrypoint is a gap. There is one selection point per role, and
#: they are all four different: ``train`` and ``infer`` are created out of
#: ``training_runtime.default_training_registry`` and
#: ``inference_runtime.default_inference_registry`` by ``run_config``'s own
#: ``training`` and ``inference`` sections, ``eval`` out of
#: ``multivac_rsi.task_evaluations`` by a task package, and ``algorithm`` out of
#: ``multivac_rsi.loop_operations`` by a position in the loop.
DRIVEN_ROLES = ("train", "infer", "eval", "perf", "algorithm")
#: ``perf`` joined on 2026-11-04. It is still not a contract in
#: ``adapters.ADAPTER_METHODS`` and it still has no run-configuration section of
#: its own -- what changed is that one of its rows is now selectable, through the
#: evaluation contract, so reading an empty entrypoint on the other one as a
#: finished answer stopped being true.

#: The phrase a row in an undriven role carries, so that "this one correctly
#: has none" is greppable and cannot be confused with "nobody has got to it".
NO_ADAPTER_MARK = "No adapter by role:"

#: The one remaining role whose rows correctly have no entry point, and why an
#: empty ``entrypoint`` on one of them is a finished answer rather than a
#: backlog item. It was two until 2026-11-04, when ``perf`` left: the mapping is
#: keyed by role, so the moment one perf row became selectable the role was
#: driven and the mark had to come off both of its rows. That is the mapping
#: working rather than a hole in it -- a role is the right granularity for "this
#: platform has nowhere to select one", and the wrong granularity for "this
#: particular library has not been done yet", which is what genai_perf said in
#: its own words for a day. Both perf rows are ``smoke_verified`` as of
#: 2026-11-05, so the role now has no row waiting on anything, and the
#: granularity argument stands on its own rather than on an example.
#:
#: This was a real question rather than a tidy-up. A release audit counted 31
#: rows with an empty entrypoint and read all 31 as missing adapters, and the
#: receipts agreed with it: every ``not_yet`` list in
#: ``docs/evidence/2026-10-31-framework-images-pushed.json`` carries the same
#: line, "no platform adapter: no entry point, so a run configuration cannot
#: select it by name", applied to all fifteen images without being asked per
#: row. For seven of those rows the line is wrong, and wrong in two different
#: ways, which is why this is a mapping and not a tuple.
#:
#: Neither entry is a judgement about how useful the library is. Both are about
#: whether this platform has a position for it to be selected into.
#:
#: This mapping is keyed by *role*, deliberately, and it is the wrong tool for a
#: row in a driven role that correctly has no adapter. That shape has not come up
#: yet. It was looked for: ``tensorrt_llm``, ``tgi`` and ``triton_server`` are
#: ``infer`` rows at ``descriptor_only`` and all three were tested against the
#: question fsdp answers. None of them matches. fsdp's finished state rests on it
#: not being an obtainable artifact at all -- ``importlib.metadata.version`` on it
#: raises, because it is a module inside torch -- while all three of these are
#: published artifacts, one of them digest-pinnable from this host today and the
#: other two behind a registry login. So they wait for something, which is what
#: their notes and ``docs/LIBRARY_SUPPORT.md``'s groups say, and marking them
#: would be a false claim.
#:
#: If such a row ever does appear, it needs a per-row field rather than this
#: mapping, and fsdp shows why: it carries ``NO_ADAPTER_MARK`` for two
#: independent reasons at once -- its role is undriven, and it is not a
#: distribution -- and one mark cannot distinguish them.
UNDRIVEN_ROLES = {
    "base": (
        "A dependency other libraries import, not a backend anybody drives. A base row IS named by "
        "a run configuration -- but through the ``framework_images`` section, which pins the "
        "distribution's version and makes ``framework_images.prepare`` read that version back out "
        "of the pushed image and refuse the image if it differs. That is the whole of what naming "
        "one means, and an entry point would add nothing to it: ``adapters.ADAPTER_METHODS`` "
        "enumerates ten adapter contracts and none of them is ``base``, no registry holds base "
        "rows, ``tests/test_library_catalog.py`` checks the registries only for ``train`` and "
        "``infer``, and ``FrameworkImageSpec`` does not accept ``base`` as a role at all -- which "
        "is why the peft, accelerate and deepspeed receipts are filed under ``train``. "
        "``docs/DELIVERY_STATE.md`` and ``scripts/sync_library_docs.py`` had already drawn the "
        "line, counting adapters for three contracts (train, infer, eval) and saying in a comment "
        "that perf and base are not contracts. The sixth row in this role got here first from the "
        "other direction: ``fsdp`` is not even a distribution, and its note already says "
        "descriptor_only is its finished state rather than a backlog entry. What would change this "
        "is not an adapter but a re-roling, and that is the owner's call rather than an adapter "
        "author's: deepspeed ships its own launcher and accelerate its own CLI, so either could be "
        "a ``train`` row with a trainer adapter behind it -- but the contents of ``base`` are a "
        "closed table the platform owner chose, held by "
        "``test_the_user_selected_libraries_are_all_present``, so a row cannot leave it quietly."),
}

#: Statuses that claim code, and must therefore name an entry point that resolves.
CLAIMS_CODE = ("adapter_unverified", "smoke_verified", "implemented")

#: An entry point the platform does not own: the task package supplies it.
TASK_PACKAGE_PREFIX = "task-package:"

#: An entry point a plugin distribution registers: ``registered:<group>:<name>``.
#: The catalog names the registration, never the module behind it, so it holds
#: no list of where plugin code lives; :func:`resolve_entrypoint` finds the one
#: entry point of that name in every installed distribution, the way a run does.
REGISTERED_PREFIX = "registered:"


def resolve_entrypoint(item: "LibraryEntry"):
    """The object an entry's ``entrypoint`` names, resolved the way a run resolves it.

    ``registered:<group>:<name>`` goes through the installed entry points of
    every distribution (``multivac_rsi.plugin_reference.installed``); ``module:attr``
    is imported. A ``task-package:`` entry point is resolved against its
    package, not here, and returns ``None``.
    """
    import importlib
    value = item.entrypoint
    if value.startswith(TASK_PACKAGE_PREFIX):
        return None
    if value.startswith(REGISTERED_PREFIX):
        from multivac_rsi.plugin_reference import installed
        group, _, name = value[len(REGISTERED_PREFIX):].rpartition(":")
        matches = [entry for entry in installed(group) if entry.name == name]
        if len(matches) != 1:
            raise LookupError(item.id + " names " + value + "; installed distributions register "
                              + str(len(matches)))
        return matches[0].load()
    module, _, attribute = value.partition(":")
    loaded = importlib.import_module(module)
    return getattr(loaded, attribute) if attribute else loaded


@dataclass(frozen=True)
class LibraryEntry:
    """One library a configuration may name."""

    role: str
    id: str
    project: str
    purpose: str
    status: str = "descriptor_only"
    entrypoint: str = ""
    notes: str = ""


CATALOG: tuple[LibraryEntry, ...] = (
    # -- training ----------------------------------------------------------
    LibraryEntry("train", "llamafactory", "hiyouga/LLaMA-Factory",
                 "configured SFT, LoRA and preference alignment",
                 status="implemented", entrypoint="multivac_rsi.trainers.llamafactory:LlamaFactoryAdapter",
                 notes="0.9.3 image prepared from the pinned ROLL base with 24 hash-locked wheels; "
                       "one SFT step on a tiny offline model verified"),
    LibraryEntry("train", "ms_swift", "modelscope/ms-swift",
                 "fine-tuning and post-training over a wide model range",
                 status="smoke_verified", entrypoint="multivac_rsi.trainers.ms_swift:MsSwiftAdapter",
                 notes="4.6.0 locked to 16 hashed wheels against the digest-pinned GPU base; on one H200 its own "
                       "swift sft CLI took the real 14B Qwen3 checkpoint through 6 steps fully offline, exit 0 in "
                       "103s, and the checkpoint read back as a rank-8 LoRA of 10,485,760 saved parameters. The loss "
                       "over those six steps is noise, not learning. 4.6.0 has no swift.llm and no train_type: the "
                       "tuner selector is tuner_type (docs/evidence/2026-10-31-library-locks.json). A platform "
                       "training adapter now exists, registered in default_training_registry beside llamafactory and "
                       "built to the same contract, because ms-swift takes the same kind of input: swift sft "
                       "<config.json> is a real entry point -- swift.cli.main reads a first positional argument "
                       "ending in .json and expands every key into --key value before dispatching -- so the recipe is "
                       "one JSON document the adapter writes and binds rather than an argument vector assembled per "
                       "request. It binds model, dataset, output_dir and add_version. Three things it refuses before "
                       "a unit is leased are ms-swift's own: the dataset is one JSON Lines file and not a directory, "
                       "because by the directory path ms-swift hands it to datasets.load_dataset and renames any "
                       "dataset_infos.json inside it, which mutates an input the executor hashes again after the run; "
                       "the first record has to satisfy one of the three shapes AutoPreprocessor dispatches on; and "
                       "add_version is pinned to false, because left at its default ms-swift appends a "
                       "v<n>-<timestamp> directory and the checkpoint lands at a path chosen by a clock. "
                       "validate_result reads <output>/checkpoint-<step> back and requires a model for tuner_type "
                       "full and a PEFT adapter for every other tuner. One thing to know before a run selects it: a "
                       "LoRA output is a checkpoint directory holding a PEFT adapter, and no inference adapter here "
                       "consumes one of those yet. On 2026-11-02 the adapter itself ran end to end on one H200 "
                       "through the real platform path rather than the library's CLI by hand: "
                       "scripts/adapter_smoke_platform.py built the rjob backend from the site profile, registered "
                       "the checkpoint and the dataset as artifacts, called adapter.prepare and then adapter.train "
                       "with the training service out of host.agent_context(), so the lease, the confined transfer, "
                       "the frozen training bootstrap, the output download and the release are all the platform's own "
                       "(artifacts/adapter-smoke/ms_swift.json). The checkpoint is Qwen3-4B-Instruct-2507, "
                       "8,060,896,487 bytes, sha256 2c2a34fc, rather than the 14B the lock used, because the tree is "
                       "read several times per run and 56 GB at the ~100 MB/s this storage gives is most of an hour "
                       "of hashing alone. exit 0, the lease released and terminal, six steps in a 3.49s train_runtime "
                       "at 1.718 steps/s and 7.67 GiB of device memory by ms-swift's own report, and the collected "
                       "output is <output>/checkpoint-6 holding adapter_config.json and a 288-tensor "
                       "adapter_model.safetensors of 5,898,240 parameters -- a rank-8 LoRA over q/k/v/o on 36 layers, "
                       "which is what the recipe asked for and what validate_result required for a tuner_type that is "
                       "not full. The loss over those six steps goes 5.69, 2.28, 4.98, 4.37, 3.64, 6.12: that is "
                       "noise on 24 rows, not learning, exactly as the library lock's own six steps were. Two defects "
                       "had to be fixed first, and neither could have been found without a real run, because the "
                       "contract tests stub the swift CLI. ms-swift points <output_dir>/last-checkpoint at each "
                       "checkpoint it saves, unconditionally, and a unit cannot hand a link back -- the confined "
                       "download refuses any tar member that is not a regular file or a directory -- so the first "
                       "attempt trained its six steps, wrote its adapter and then lost the entire output to \"artifact "
                       "download cannot contain unsafe members\" (artifacts/adapter-smoke/ms_swift-link-refused.json). "
                       "The configured command is now a prelude that runs swift.cli.main sft and then removes any "
                       "symlink under the output, printing each one, so the run log carries \"removed output link "
                       "last-checkpoint\" as the record that it happened. The second was in the smoke driver, not the "
                       "adapter: it read TrainResult.logs, which does not exist, and threw after training had "
                       "finished, the checkpoint had been collected and validate_result had accepted it. What one run "
                       "does not show is still most of why ms-swift would be chosen: no RLHF trainer, no megatron "
                       "backend, no sequence parallelism, no export or quantisation path, none of its own dataset "
                       "hub, tuner_type full never exercised, and no inference adapter here consumes a PEFT adapter "
                       "directory yet, so the candidate this produces cannot be fed to one. The six steps above are "
                       "now the adapter's as well as the library's, but they are still six steps."),
    LibraryEntry("train", "axolotl", "axolotl-ai-cloud/axolotl",
                 "SFT, LoRA and preference training from config files",
                 notes="Blocked upstream, and building from its own repo does not help. "
                       "The wheel built from axolotl-ai-cloud/axolotl at commit ae96f5ce "
                       "(0.21.2.dev0) declares, in its own metadata, both "
                       "'peft==0.21.2' and 'transformers==5.22.0'; peft 0.21.2's "
                       "peft/utils/constants.py does 'from transformers import "
                       "BloomPreTrainedModel', which transformers 5.x removed. So the 125 "
                       "locked wheels install offline cleanly and then 'import axolotl' "
                       "dies in peft. Both hard pins come from axolotl itself, so this is "
                       "its own pin pair rather than a resolution this platform chose, and "
                       "the PyPI release 0.21.1 fails identically. Pinning some third "
                       "transformers that satisfies peft would be a hand-resolved "
                       "environment, not axolotl's, so the status stays where it is until "
                       "upstream's pins agree with each other"),
    LibraryEntry("train", "unsloth", "unslothai/unsloth",
                 "memory- and speed-oriented fine-tuning and post-training",
                 status="image_prepared",
                 notes="2026.10.11 locked to 17 hashed wheels against the digest-pinned GPU "
                       "base, moving peft to 0.21.2; on one H200 it loaded the real 14B Qwen3 "
                       "checkpoint and a rank-8 LoRA trained for 10 steps, loss 6.897 to "
                       "6.4071 at a peak of 27.91 GiB. Its own fast path did not engage: the "
                       "triton_kernels and xformers it expects do not match this base and it "
                       "declined to patch the MLP autograd, so no speed or memory claim "
                       "follows from this run (docs/evidence/2026-10-31-library-locks.json)"
                       " An image now carries it: 2026.10.11 built from the digest-pinned GPU base with the lock's 1"
                       "7 wheels, pushed by digest and probed back out of the pushed image (docs/evidence/2026-11-04"
                       "-training-images-pushed.json). As with openrlhf the re-resolution produced the same 17 wheel"
                       "s and a different requirements_sha256 from the lock's, so a pinned dependency moved since 20"
                       "26-10-31 and the 2026-10-31 wheelhouse was not kept to say which. Its probe reads the instal"
                       "led version instead of importing unsloth, because unsloth's import refuses a machine with no"
                       " NVIDIA GPU and prepare probes on the control host -- so this receipt says the image carries"
                       " unsloth, not that unsloth runs in it. Still no platform training adapter."),
    LibraryEntry("train", "trl", "huggingface/trl",
                 "post-training components: SFT, DPO, GRPO",
                 status="smoke_verified", entrypoint="multivac_rsi.trainers.trl:TrlSftAdapter",
                 notes="1.17.1 locked to 54 hashed wheels against python@sha256:78387bc3 with"
                       " torch==2.9.1+cpu; an SFTTrainer run with no network at all took a"
                       " 134,515,008-parameter model through twelve supervised steps, loss"
                       " 5.1235 to 2.2891 and token accuracy 0.41 to 0.64 in 17.55s"
                       " (docs/evidence/2026-10-31-library-locks.json)"
                       ". Image built and pushed by digest to the operator's own repository on"
                       " 2026-10-31, and prepare read every one of its package versions back out"
                       " of the pushed image before accepting it"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform"
                       " adapter, so no run configuration can select it by name"
                       " An adapter now exists, multivac_rsi.trainers.trl:TrlSftAdapter, registered in default_training_r"
                       "egistry beside llamafactory and ms-swift and built to the same contract, because TRL takes t"
                       "he same kind of input: trl sft --config <file> is a real entry point, TrlParser reads the fi"
                       "le with yaml.safe_load and spreads its keys over the four dataclasses the sft script takes, "
                       "so the recipe is one flat document the adapter writes and binds. It binds model_name_or_path"
                       ", dataset_name, output_dir and push_to_hub, pins HF_HUB_OFFLINE in the plan environment, and"
                       " refuses three things that are TRL own: the DatasetMixtureConfig datasets field, because mai"
                       "n prefers it over dataset_name and only warns, so a recipe that set it would train on a Hub "
                       "mixture while the hash-verified dataset input went unread; a recipe env key, because TrlPars"
                       "er pops env and exports every key in it; and a dataset_train_split other than train, because"
                       " one data file loads as a single split. validate_result reads the output root rather than a "
                       "checkpoint directory, because main ends with trainer.save_model(output_dir). tests/test_trl_"
                       "training.py covers it, 24 tests on real CPU leases with the library stubbed."
                       " On 2026-11-04 the adapter itself ran end to end on one H200 through the real platform path:"
                       " scripts/adapter_smoke_platform.py built the rjob backend from the site profile, registered "
                       "the checkpoint and the dataset directory as artifacts, called adapter.prepare and then adapt"
                       "er.train with the training service out of host.agent_context(), so the lease, the confined t"
                       "ransfer, the frozen training bootstrap, the output download and the release are all the plat"
                       "form's own (artifacts/adapter-smoke/trl.json, job adpsmoke-trl-20261104-132919-dabd36-601522"
                       "89). The checkpoint is Qwen3-4B-Instruct-2507, 8,060,896,487 bytes, sha256 2c2a34fc, the sam"
                       "e one the ms-swift smoke used. exit 0, the lease released and terminal, 328.6s wall for the "
                       "whole stage, and TRL's own report is six steps in a 2.824s train_runtime at 2.125 steps/s wi"
                       "th train_loss 4.873. The collected output is at the ROOT of the output directory, not in a c"
                       "heckpoint directory, because trl.scripts.sft.main ends with trainer.save_model(output_dir): "
                       "adapter_config.json naming peft 0.21.2, lora_alpha 16, r 8 over q/k/v/o, beside a 23,631,240"
                       "-byte adapter_model.safetensors of 288 tensors and 5,898,240 parameters -- a rank-8 LoRA ove"
                       "r 36 layers, which is what the recipe asked for and what validate_result required. The loss "
                       "over those six steps goes 4.741, 4.378, 4.775, 3.782, 5.544, 6.018: that is noise on 24 rows"
                       ", not learning, exactly as ms-swift's own six steps were. Two defects had to be fixed first "
                       "and neither could have been found without a real run, because the contract tests stub the li"
                       "brary. The dataset was bound as one JSON Lines file, the way ms-swift has to have it, and da"
                       "tasets 5.1.0 refuses a path to a single data file -- all four combinations were then measure"
                       "d in the image: a file path fails and a directory holding that same file loads as one train "
                       "split, under either name -- so the first attempt leased a card, transferred 8 GB of checkpoi"
                       "nt and died in load_dataset before the model was touched. The second attempt got the model o"
                       "nto the device and the progress bar to 0/6 and died in triton/runtime/cache.py with Invalid "
                       "cross-device link, the Landlock ABI 1 rename behaviour this platform already carries a fix f"
                       "or; the adapter now takes the same triton_cache_manager option pinned_program has. What one "
                       "run does not show is most of why TRL would be chosen: DPO, GRPO, KTO, RLOO and the reward tr"
                       "ainer are separate subcommands with their own configuration dataclasses and none was run, th"
                       "ere is no multi-device or deepspeed path here, the 2026-10-31 CPU image and its torch 2.9.1+"
                       "cpu were not what ran -- this is a new GPU-base image that also had to pull numpy to 2.5.4, "
                       "because trl's pyarrow 26.0.1 checks for numpy>=2.0 at import and the base carries 1.26.4 -- "
                       "and no inference adapter here consumes a PEFT adapter directory yet, so the candidate this p"
                       "roduces cannot be fed to one."),
    LibraryEntry("train", "verl", "volcengine/verl",
                 "distributed RL post-training: rollout, reward, policy update",
                 status="image_prepared",
                 notes="0.9.1 locked to 9 hashed wheels against the digest-pinned GPU base; "
                       "on one H200 its own PPO clip objective drove 10 steps on the real 14B "
                       "Qwen3 checkpoint with a rank-8 LoRA, moving the importance ratio from "
                       "1.0 to 1.06005 and the KL penalty to 0.1039, so the policy really "
                       "moved. Only the algorithm core ran: ray, the FSDP and Megatron "
                       "workers and the rollout engine need more than one GPU "
                       "(docs/evidence/2026-10-31-library-locks.json)"
                       " An image now carries it: 0.9.1 built from the digest-pinned GPU base with the lock's 9 whee"
                       "ls, pushed by digest and probed back out of the pushed image (docs/evidence/2026-11-04-train"
                       "ing-images-pushed.json). The resolution reproduced the lock's own requirements_sha256 exactl"
                       "y. One thing the image makes explicit that the lock's note did not: verl's lock moves transf"
                       "ormers from the base's 5.2.0 to 5.10.4, so this layer is not shareable with a library pinned"
                       " to the base's own transformers. Still no platform training adapter."),
    LibraryEntry("train", "dare", "yjyddq/DARE",
                 "diffusion language model training and alignment",
                 status="library_locked",
                 notes="SFT/PEFT/RL and preference optimization over LLaDA, Dream, SDAR. The "
                       "project field used to be the bare string 'dare'; the upstream is "
                       "yjyddq/DARE, pinned at commit a464293a, confirmed both by the arXiv "
                       "HTML of its paper and by GitHub's repository search, and its README "
                       "matches every term of this row. It vendors its own forks of verl and "
                       "OpenCompass, so this row no longer waits on those being adapted "
                       "separately. DARE has no pyproject.toml and no setup.py, so there is "
                       "no wheel to lock and the commit is the version; what is hash-locked "
                       "is transformers 4.57.1 from its own requirements.txt, a 2-wheel delta "
                       "against the base's 5.2.0. On one H200 its own dllm_core_algos exposed "
                       "the paper's seven objectives, its own _forward_process_d1 masked real "
                       "tokens, and two objectives drove four optimizer steps each on the real "
                       "14B with a LoRA. It was NOT run against a diffusion LM: SDAR's "
                       "trust_remote_code needs an older transformers than DARE's own pin, and "
                       "that single gate is what remains "
                       "(docs/evidence/2026-10-31-library-locks.json)"),
    LibraryEntry("train", "openrlhf", "OpenRLHF/OpenRLHF",
                 "RLHF and agent RL organized over Ray",
                 status="image_prepared",
                 notes="0.11.2 locked to 16 hashed wheels against the digest-pinned GPU base; "
                       "on one H200 its own Actor loaded the real 14B Qwen3 checkpoint with a "
                       "rank-8 LoRA and its GPTLMLoss drove 12 steps, loss 6.3438 to 3.9375 "
                       "at 826.9 train tokens/s. The RLHF half is untested: PolicyLoss takes "
                       "a different signature in this version and the ray actor/critic/reward "
                       "topology it exists to orchestrate needs more than one GPU "
                       "(docs/evidence/2026-10-31-library-locks.json)"
                       " An image now carries it: 0.11.2 built from the digest-pinned GPU base with the lock's 16 wh"
                       "eels, pushed by digest and probed back out of the pushed image (docs/evidence/2026-11-04-tra"
                       "ining-images-pushed.json). The resolution reproduced the lock's own requirements_sha256 exac"
                       "tly. As with verl the image makes a conflict explicit: openrlhf's lock moves transformers to"
                       " 5.15.0 and adds deepspeed 0.19.6 and ray 2.55.0. Still no platform training adapter."),
    LibraryEntry("train", "roll", "alibaba/ROLL",
                 "reinforcement learning for large models across post-training flows",
                 status="library_locked",
                 notes="0.3.0 built from alibaba/ROLL at commit d3506ea9, inside the digest- "
                       "pinned GPU base, and locked to a single hashed wheel because that "
                       "base already carries every ROLL dependency -- pip resolved 0 to "
                       "fetch, which is the measured form of this row's old note that ROLL's "
                       "image is the base the prepared images derive from. On one H200 its "
                       "own default_actor_model_provider loaded the real 14B Qwen3 "
                       "checkpoint, 12 steps took the loss 6.3336 to 3.9259, and its own "
                       "AdaptiveKLController moved on a measured adapter-vs-base KL of 0.561. "
                       "The ray-orchestrated pipeline did not run "
                       "(docs/evidence/2026-10-31-library-locks.json)"),
    LibraryEntry("train", "slime", "THUDM/slime",
                 "RL training with tight training/rollout coupling",
                 status="library_locked",
                 notes="0.4.0 built from THUDM/slime at commit 540ea919 inside the digest- "
                       "pinned GPU base and locked to 33 hashed wheels; slime ships no PyPI "
                       "wheel, so the commit is the version. On one H200 its own "
                       "compute_policy_loss drove 10 optimizer steps on the real 14B Qwen3 "
                       "checkpoint with a LoRA, loss -0.000023 to -0.191174, while its own "
                       "importance_weights saw the ratio move 1.0 to 1.0755 and its own "
                       "compute_approx_kl saw 0.0 to 0.300, and its deepscaler rule-based "
                       "reward scored a correct boxed answer 1 against a wrong one 0. The "
                       "checkpoint was loaded by transformers and peft, not by slime's own "
                       "Megatron backend, and no SGLang rollout ran "
                       "(docs/evidence/2026-10-31-library-locks.json)"),
    LibraryEntry("train", "nemo_rl", "NVIDIA/NeMo-RL",
                 "distributed RL post-training in the NVIDIA stack",
                 notes="The Python floor is NOT the blocker, which an earlier reading of "
                       "this row got wrong. HEAD and v0.6.0+ ask for Python >=3.13.13 and "
                       "this base has 3.12.3, but v0.5.0 asks only for >=3.12, so it "
                       "resolves here: 51 hashed wheels against the digest-pinned base from "
                       "commit 6c708930. The real blocker is upstream packaging. v0.5.0's "
                       "pyproject.toml says [tool.setuptools] packages = [\"nemo_rl\"], "
                       "which is an explicit list and not recursive, so the built wheel "
                       "nemo_rl-0.5.0rc0 contains exactly two modules, __init__.py and "
                       "package_info.py, and none of the subpackages the library actually "
                       "lives in. Installing it gives a stub. NVIDIA drive it with uv over "
                       "the source tree, so they never hit this. Getting a real result needs "
                       "either upstream's packages list fixed or the checkout run on "
                       "PYTHONPATH the way the dare row does it"),
    LibraryEntry("train", "megatron_lm", "NVIDIA/Megatron-LM",
                 "large-scale pretraining with model and pipeline parallelism",
                 status="image_prepared",
                 notes="megatron-core 0.20.0 locked to a single hashed wheel against the "
                       "digest-pinned GPU base, which needs nothing added; on one H200 a "
                       "GPTModel built from its transformer-engine-free local layer spec took "
                       "24 optimizer steps at tensor and pipeline parallel degree 1, loss 7.1 "
                       "to 0.033 at 19,073.8 train tokens/s. None of the parallelism it is "
                       "chosen for, and no transformer_engine path, was exercised "
                       "(docs/evidence/2026-10-31-library-locks.json)"
                       " An image now carries it: 0.20.0 built from the digest-pinned GPU base with the lock's one w"
                       "heel, pushed by digest and probed back out of the pushed image (docs/evidence/2026-11-04-tra"
                       "ining-images-pushed.json). The resolution reproduced the lock's own requirements_sha256 exac"
                       "tly, so what the image carries is what the H200 result was measured against. Still no platfo"
                       "rm training adapter, so no run configuration can select it by name, and megatron-core ships "
                       "no CLI: an adapter for it has to drive the library through a program rather than a configure"
                       "d command line, which is what llamafactory and ms-swift both have and this does not."),
    LibraryEntry("train", "litgpt", "Lightning-AI/litgpt",
                 "pretraining, fine-tuning and deployment recipes",
                 status="image_prepared",
                 notes="0.5.13 locked to 9 hashed wheels against the digest-pinned GPU base, "
                       "and the only GPU lock so far that changes nothing the base already "
                       "carries; on one H200 its own 162,322,944-parameter GPT took 24 "
                       "optimizer steps, loss 10.9252 to 0.006 and next-token accuracy to 1.0 "
                       "at 31,769.9 train tokens/s. No checkpoint was converted "
                       "(docs/evidence/2026-10-31-library-locks.json)"
                       " An image now carries it: 0.5.13 built from the digest-pinned GPU base with the lock's 9 whe"
                       "els, pushed by digest and probed back out of the pushed image (docs/evidence/2026-11-04-trai"
                       "ning-images-pushed.json). The resolution reproduced the lock's own requirements_sha256 exact"
                       "ly. The first push attempt failed on the probe rather than the build: litgpt exposes no __ve"
                       "rsion__, so the smoke command had to read the installed version through importlib.metadata. "
                       "Still no platform training adapter."),
    # -- inference ---------------------------------------------------------
    LibraryEntry("infer", "vllm_batch", "vllm-project/vllm",
                 "high-throughput batch generation on a frozen checkpoint",
                 status="implemented", entrypoint="multivac_rsi.inferencers.vllm:VllmBatchAdapter",
                 notes="0.20.2 pinned prebuilt image verified; loads a checkpoint the training adapter "
                       "produced. The Driver side is a separate service (managed-vllm)"),
    LibraryEntry("infer", "sglang", "sgl-project/sglang",
                 "inference and serving with structured generation",
                 status="smoke_verified", entrypoint="multivac_rsi.inferencers.sglang:SglangBatchAdapter",
                 notes="0.5.6 locked to 46 hashed wheels against the digest-pinned GPU base; on one H200 it served "
                       "the real 14B Qwen3 checkpoint at 453.9 output tokens/s over 8 concurrent requests, and its "
                       "greedy decode came out byte-identical to transformers' own on all three probes. It installs "
                       "torch 2.9.1+cu128 over the base's 2.10.0+cu130 (docs/evidence/2026-10-31-library-locks.json). "
                       "A platform inference adapter now exists, registered in default_inference_registry beside "
                       "vllm_batch and built to the same contract: one INFER lease, a worker that checks the "
                       "candidate and items identities and the dependency pins both before and after generating, and "
                       "a predictions.json whose protocol_sha256 covers the worker source. Two things in it are "
                       "SGLang's rather than a preference. Engine.generate returns no prompt text, so there is no "
                       "echoed prompt to compare the way the vLLM worker does: the worker tokenizes with the "
                       "checkpoint's own tokenizer, sends input_ids, and requires SGLang's own meta_info "
                       "prompt_tokens to equal the length it sent. And sampling.n is the adapter's, repeating each "
                       "item's ids n times in one batch and grouping the completions back by position, so n means "
                       "here what it means in the vLLM adapter without depending on how a release spells it. On "
                       "2026-11-02, after the worker was guarded, the adapter ran end to end on one H200 through the "
                       "real platform path rather than the worker script by hand: scripts/adapter_smoke_platform.py "
                       "built the rjob backend from the site profile, registered the checkpoint and the items as "
                       "artifacts, and called adapter.run with the inference service out of host.agent_context(), so "
                       "the lease, the confined tar transfer, the exec and the release are all the platform's own "
                       "(artifacts/adapter-smoke/sglang.json). The checkpoint is Qwen3-4B-Instruct-2507, "
                       "8,060,896,487 bytes, sha256 2c2a34fc, and deliberately not the 14B the lock used: the worker "
                       "hashes the whole model directory twice and the artifact store and the transfer each read it "
                       "again, so the tree is read five times per run, and 56 GB at the ~100 MB/s this storage gives "
                       "would have been most of an hour of hashing alone. exit 0, the lease released and terminal, 8 "
                       "items at one sample each, 146 prompt tokens and 155 completion tokens, every count a measured "
                       "integer; all eight answers are right, 127x31=3937 among them. The first attempt did not get "
                       "that far, and what it found is the reason the worker now carries an __main__ guard: Engine "
                       "starts its scheduler and detokenizer with multiprocessing's spawn method, a spawned child "
                       "re-imports the worker as __main__, and the unguarded body ran again in each child until "
                       "multiprocessing refused a process started during that import. Both children died and the "
                       "parent sat in pipe_read holding the card at 125 W and 0% utilisation until it was killed "
                       "twelve minutes later, reporting nothing (artifacts/adapter-smoke/sglang-spawn-hang.txt). The "
                       "second run also confirms the checks and not only the plumbing: predictions.json carried the "
                       "model, items and protocol digests the adapter had computed before the lease existed; "
                       "meta_info['prompt_tokens'] equalled the length of the ids each request was given on every "
                       "row, which is the alignment check tokenizing in the worker was for; and validate_result "
                       "accepted the shape, the alignment and the token counts. Decoding agrees with the lmdeploy "
                       "adapter on the same checkpoint and the same prompts, text for text, with the same 146 prompt "
                       "tokens; sglang's completion_tokens is one higher per row because it counts the stop token. "
                       "The contract tests are unchanged (tests/test_sglang_batch_adapter.py, with the worker "
                       "stubbed, so they could never have caught the spawn hang). What one run does not show: n>1, "
                       "tp_size>1, any model family other than qwen3, and the server entry point -- only in-process "
                       "Engine has run here. The adapter measures no generation time of its own, so there is no "
                       "adapter-side tokens/s; the 418.6s lease was dominated by moving and hashing 8 GB, and the "
                       "453.9 tok/s above is still the library's number and not the adapter's."
                       " A second adapter for the same library now exists, against a different contract: managed-sglang "
                       "in multivac_rsi.driver_services, one implementation of the managed model service "
                       "(docs/MANAGED_DRIVER_SERVICES.md), which serves an OpenAI-compatible endpoint for a run's "
                       "Driver rather than generating a batch. It has not served here. Every flag and response field "
                       "it depends on was read out of this locked 0.5.6 release rather than guessed -- "
                       "sglang.launch_server, the five CLI flags, the model card's max_model_len, /tokenize's "
                       "prompt-string request, and the allow_auto_truncate-gated ValueError that the OpenAI serving "
                       "base turns into a 400 -- but SGLang's HTTP server has never been launched on this cluster, "
                       "only the in-process Engine has, and no digest-pinned image carries SGLang, so no configuration "
                       "can name one for its image. SGLang's lock also replaces the GPU base's torch, so that image is "
                       "a layer of its own. This row stays smoke_verified and keeps naming the batch adapter: the "
                       "status is about the library, and one entry holds one entry point "
                       "(docs/development_records/2026-11-04-model-service-contract.md)"),
    LibraryEntry("infer", "tensorrt_llm", "NVIDIA/TensorRT-LLM",
                 "compiled inference for NVIDIA GPUs",
                 notes="Wants its own base image rather than this one, and the reason is "
                       "measured, not guessed. Resolving it needs two indexes, because "
                       "'colored' is not on pypi.nvidia.com, and the resulting torch "
                       "2.9.1+cu128 replaces the base's torch, after which the base's own "
                       "vllm/_C.abi3.so and transformer_engine fail with 'undefined symbol: "
                       "c10_cuda_check_implementation'. Two further layers were found and "
                       "worked around: OpenMPI here defaults to UCX, which cannot create an "
                       "endpoint ('ucp_ep_create failed: Address not valid'), fixed with "
                       "OMPI_MCA_pml=ob1 and OMPI_MCA_btl=self,vader,tcp; and mpi4py.futures "
                       "re-imports __main__ by path, so a stdin heredoc dies on "
                       "'<stdin>' and the runner has to be a real file. What is still open "
                       "is that its executor pins CPU 0 while the job's cpuset grants only "
                       "[14, 15]. So two gates remain: a base image built around its own "
                       "torch, which is the image-push lane, and either a cpuset that "
                       "includes CPU 0 or an executor setting that does not pin. Both gates were"
                       " looked at again on 2026-11-04 and both narrowed. The first one is not solvable by"
                       " the prebuilt route that carried deepspeed, browsergym, ollama and tgi: NVIDIA's"
                       " own containers would supply a base built around its torch, but nvcr.io refuses"
                       " anonymous manifest reads from this host -- 401 Unauthorized on six of seven"
                       " attempts across six tags, including nvidia/tensorrt-llm/release -- so there is no"
                       " digest to pin without a registry credential the site profile does not hold. That"
                       " makes gate one a choice between building the layer here and obtaining NGC access,"
                       " rather than work someone has simply not done. The second gate held up: three CPU"
                       " jobs on three different hosts were granted cpusets [14, 15], [92, 95, 188, 191]"
                       " and [46, 47, 142, 143], none of which contains CPU 0. That is three observations"
                       " and not a proof about every allocation, which is the reason to prefer the other"
                       " half of the gate -- an executor setting that does not pin -- since it does not"
                       " depend on what the scheduler happens to hand out. One thing this row understates:"
                       " it is descriptor_only, yet it installed offline from a two-index lock, imported,"
                       " and linked TensorRT 10.14.1.48 against a visible H200, which is further than that"
                       " status suggests. It is not library_locked because that rung requires a real"
                       " result out of the pinned base and no engine was ever built, so the status is"
                       " right and the reason is worth stating rather than leaving a reader to wonder."
                       " Deferred by decision on 2026-11-04, which is a different thing from blocked and"
                       " the part of this row least likely to expire: the registry question above went to"
                       " the platform owner, who decided not to adapt this library for now -- so no NGC"
                       " account, no credential, and not built from source either. Nobody is working this"
                       " row. What would reopen it is that decision changing, not new evidence; the"
                       " evidence is already here"
                       " . Which machine measured that 401 is worth naming, because the tgi row shows the"
                       " conflation it invites: it was the control host, which has the site egress proxy, and"
                       " a credential that satisfied it would still leave the second gate tgi ran into -- the"
                       " cluster node does the pull, has no route of its own to a public registry, and a"
                       " digest it cannot reach is not usable however it was authenticated"),
    LibraryEntry("infer", "lmdeploy", "InternLM/lmdeploy",
                 "quantization, batch inference and serving",
                 status="smoke_verified", entrypoint="multivac_rsi.inferencers.lmdeploy:LmdeployBatchAdapter",
                 notes="0.18.0 locked to 33 hashed wheels against the digest-pinned GPU base; TurboMind loaded the "
                       "real 14B Qwen3 checkpoint in 26.9s and generated at 248.9 output tokens/s over 8 batched "
                       "requests, greedy decode byte- identical to transformers' own on all three probes. It keeps "
                       "the base's torch 2.10.0+cu130 and upgrades transformers to 5.22.1 "
                       "(docs/evidence/2026-10-31-library-locks.json). A platform inference adapter now exists, "
                       "registered in default_inference_registry beside vllm_batch, with the same contract and the "
                       "same two departures as the sglang one, plus a third that is LMDeploy's own: it has "
                       "chat-template machinery that picks a template class by matching the model path and has to be "
                       "told which one when matching fails, and the adapter deliberately does not use it -- it "
                       "renders the checkpoint's own template and hands LMDeploy the rendered text with "
                       "do_preprocess=False, then requires Response.input_token_len to equal its own tokenization of "
                       "that same string, which is also what proves do_preprocess=False did not wrap the text in a "
                       "template again. n is the adapter's here by necessity: GenerationConfig.n documents that only "
                       "1 is supported. backend selects turbomind or pytorch, and only turbomind has ever run on this "
                       "cluster. On 2026-11-02 the adapter itself ran end to end on one H200, through the real "
                       "platform path rather than the worker script by hand: scripts/adapter_smoke_platform.py built "
                       "the rjob backend from the site profile, registered the checkpoint and the items as artifacts, "
                       "and called adapter.run with the inference service out of host.agent_context(), so the lease, "
                       "the confined tar transfer, the exec and the release are all the platform's own "
                       "(artifacts/adapter-smoke/lmdeploy.json). The checkpoint is Qwen3-4B-Instruct-2507, "
                       "8,060,896,487 bytes, sha256 2c2a34fc, and deliberately not the 14B the lock used: the worker "
                       "hashes the whole model directory twice and the artifact store and the transfer each read it "
                       "again, so the tree is read five times per run, and 56 GB at the ~100 MB/s this storage gives "
                       "would have been most of an hour of hashing alone. exit 0, the lease released and terminal, 8 "
                       "items at one sample each, 146 prompt tokens and 144 completion tokens, every count a measured "
                       "integer; all eight answers are right, 127x31=3937 among them. TurboMind loaded the checkpoint "
                       "in about 3s. The run exercises the checks and not only the plumbing: predictions.json came "
                       "back carrying the model, items and protocol digests the adapter had computed before the lease "
                       "existed; Response.input_token_len equalled the adapter's own tokenization of the rendered "
                       "prompt on every row, which is what proves do_preprocess=False passed the text through instead "
                       "of wrapping it in a template again; and validate_result accepted the output shape, the prompt "
                       "alignment and the token counts. The contract tests are unchanged "
                       "(tests/test_lmdeploy_batch_adapter.py, 15 tests). What one run does not show: the pytorch "
                       "backend, any quantization path, n>1, tp>1, and any model family other than qwen3. The adapter "
                       "also measures no generation time of its own, so there is no adapter-side tokens/s to report "
                       "-- the 334.9s the lease took is dominated by moving and hashing 8 GB, and the 248.9 tok/s "
                       "above is still the library's number and not the adapter's."),
    LibraryEntry("infer", "llama_cpp", "ggml-org/llama.cpp",
                 "lightweight GGUF and quantized inference",
                 status="image_prepared",
                 notes="llama-cpp-python 0.3.36 locked to 6 hashed wheels against"
                       " python@sha256:78387bc3 -- a prebuilt CPU wheel from the project's own"
                       " index, so no compiler is needed. With no network at all it loaded a"
                       " 491MB Q4_K_M GGUF in 1.16s and generated 32 tokens at 24.6 tok/s on"
                       " four threads, answering all three prompts correctly"
                       " (docs/evidence/2026-10-31-library-locks.json)"
                       ". Image built and pushed by digest to the operator's own repository on"
                       " 2026-10-31, and prepare read every one of its package versions back out"
                       " of the pushed image before accepting it"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json). On 2026-11-04 what"
                       " stands between this row and an adapter was measured rather than assumed, and it"
                       " is an input asset rather than anything in this platform: there is no .gguf file"
                       " anywhere on this deployment, on either filesystem. An exhaustive find over the"
                       " shared storage and the control host's own disk returned nothing -- the 491MB"
                       " Qwen2.5-0.5B-Instruct Q4_K_M the lock loaded was job-local and is gone -- and the"
                       " pinned image cannot make one from what the storage does hold. Inside that exact"
                       " digest (adpsmoke-llama-cppprobe-20261104-124856-37404610, Succeeded) a real"
                       " safetensors shard of the Qwen3 4B checkpoint handed to llama_cpp.Llama answered"
                       " ValueError: Failed to load model from file, and gguf, torch, transformers,"
                       " safetensors and sentencepiece are all ModuleNotFoundError there, with no"
                       " convert_hf_to_gguf script anywhere in the image -- so it can neither load a"
                       " checkpoint this deployment has nor convert one into what it wants. An adapter"
                       " written now could be contract-tested and never driven, which is the one thing"
                       " this catalog is meant to stop. The next step is one quantized GGUF placed on the"
                       " shared storage, which is an operator action and not an adapter"),
    LibraryEntry("infer", "mlx_lm", "ml-explore/mlx-lm",
                 "local inference and fine-tuning, on Apple Silicon and now on Linux too",
                 status="smoke_verified", entrypoint="multivac_rsi.inferencers.mlx_lm:MlxLmBatchAdapter",
                 notes="this row used to say no unit here could run it, because mlx was Apple"
                       " silicon only. That stopped being true: mlx 0.32.4 publishes"
                       " manylinux_2_35_x86_64 wheels and there is a Linux-only mlx-cpu build of"
                       " the same version, which mlx-lm reaches through its mlx[cpu] extra -- the"
                       " plain dependency is still Darwin-gated, so installing mlx-lm alone on"
                       " Linux silently leaves mlx out. 0.32.2 is locked to 34 hashed wheels"
                       " against python@sha256:78387bc3 and the image is built, pushed"
                       " digest-pinned and probed. Inside that digest, with no network at all, it"
                       " loaded a real 134,515,008-parameter checkpoint in 0.44s on"
                       " Device(cpu, 0) and generated 48 tokens over two prompts in 11.4s; the"
                       " first completion was correct and the second was arithmetically wrong,"
                       " which is a 135M model being weak rather than mlx failing"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json). A platform"
                       " inference adapter now exists, registered in default_inference_registry beside"
                       " vllm_batch, sglang and lmdeploy and built to the same contract: one INFER"
                       " lease, a worker that checks the candidate and items identities and the"
                       " dependency pins both before and after generating, and a predictions.json whose"
                       " protocol_sha256 covers the worker source. Its API facts were read off this"
                       " pinned digest by two probe jobs rather than from upstream documentation"
                       " (adpsmoke-mlxprobe-20261104-122906-47016727 and"
                       " adpsmoke-mlxprobe2-20261104-123215-35911914, both Succeeded): mlx_lm.load"
                       " takes a path and a trust_remote_code, which the adapter pins off because the"
                       " candidate is the thing under test; TokenizerWrapper really does expose encode"
                       " and apply_chat_template; stream_generate accepts a list of ids and yields one"
                       " GenerationResponse per step whose text is incremental and whose prompt_tokens"
                       " and generation_tokens are cumulative, so the last response is the"
                       " measurement; and make_sampler takes temp, top_p, min_p, min_tokens_to_keep,"
                       " top_k and three xtc arguments and nothing else, which the adapter checks"
                       " because stream_generate's **kwargs would swallow a misspelling. Four things"
                       " are mlx-lm's rather than a preference. The lease must carry gpu 0 and"
                       " __post_init__ refuses anything else: what Linux got is mlx-cpu, the digest's"
                       " own mx.default_device() is Device(cpu, 0), and a card asked for would be"
                       " leased, charged and held at idle for the whole run, so this is the one"
                       " adapter here that cannot take a GPU. The worker tokenizes and sends ids so"
                       " that the alignment check is exact, and requires the library's own"
                       " prompt_tokens to equal the number it sent -- measured equal on both probe"
                       " rows, 25 and 21. The counters being cumulative means no number in the output"
                       " is derived by counting pieces. And sampling.n is the adapter's, because"
                       " stream_generate has no sample count; n above 1 is refused unless temp is"
                       " above 0, since n greedy samples of one prompt are the same string n times."
                       " The second probe also measured what a run will cost: the real 4B Qwen3"
                       " checkpoint (4,022,468,096 parameters) loaded in 4.46s on four CPUs and"
                       " generated 32 tokens over two prompts in 78.02s at a peak of 8.09 GB, so"
                       " roughly 0.4 output tokens/s -- 127x31 came back as 3937, and the second"
                       " prompt came back as an echo of itself, which is a small instruct model on a"
                       " terse instruction. Contract tests are"
                       " tests/test_mlx_lm_batch_adapter.py, with the library stubbed, so they could"
                       " never catch anything that needs mlx itself. On 2026-11-04 the adapter ran end"
                       " to end through the real platform path rather than the worker script by hand:"
                       " scripts/adapter_smoke_platform.py built the rjob backend from the site profile,"
                       " registered the checkpoint and the items as artifacts, and called adapter.run with"
                       " the inference service out of host.agent_context(), so the lease, the confined tar"
                       " transfer, the exec and the release are all the platform's own"
                       " (artifacts/adapter-smoke/mlx_lm.json). The unit was a CPU job, gpu=0, 4 CPU, 64"
                       " GB, job adpsmoke-mlx-lm-20261104-130059-8787bb-60834699. The checkpoint is the"
                       " same Qwen3-4B-Instruct-2507 the sglang, lmdeploy and ms_swift smokes used,"
                       " 8,060,896,487 bytes, sha256 2c2a34fc. exit 0, the lease released and terminal,"
                       " 554.5s of lease for a 575.4s stage; 8 items at one sample each, 146 prompt tokens"
                       " -- the same 146 the sglang and lmdeploy adapters measured on these items, which"
                       " is a cross-check on the chat template rather than a coincidence -- and 109"
                       " completion tokens, every count a measured integer. All eight answers are right,"
                       " 127x31=3937 among them, and predictions.json records Device(cpu, 0) with a 1.98s"
                       " load. Two of the eight stopped on the 24-token limit rather than an end of text"
                       " (finish_reason length), which is the configured limit and not a defect. Three"
                       " things the run found, none of them in the adapter. The first two were the same"
                       " defect twice over, and both are about leasing from a pool outside the site"
                       " profile's namespace: the backend refuses to guess a worker interpreter when"
                       " bash -lc command -v python3 fails and this image is one where it does"
                       " (docs/CONFIGURED_WORKER_PYTHON.md records the same symptom for the ROLL digest),"
                       " so the smoke driver gained a --worker-python it had never needed; and then,"
                       " keyed interpreter in hand, the run still died one stage in because the backend"
                       " builds the relay's ssh user from ssh_namespace while --namespace only moves the"
                       " submit and the observations, so the pod was addressed in the site's namespace and"
                       " answered Permission denied (publickey). That cost two leases before it was"
                       " instrumented, and the message names a key rather than the namespace. The driver"
                       " now defaults ssh_namespace to the submit namespace; whether the backend itself"
                       " should derive or refuse that pair is left alone deliberately, because"
                       " tests/test_rjob_rlaunch.py constructs the two as different on purpose. Third, 0.4"
                       " output tokens/s on four CPUs is what this costs: the generation dominated the"
                       " lease, not the 8 GB transfer, which is the opposite of every GPU adapter here."
                       " What one run does not show: n>1 and therefore any sampler but greedy, a chat=None"
                       " raw-prompt run, any model family but qwen3, mlx-lm's own batch_generate, and"
                       " anything at all about mlx on Apple Silicon, which is the hardware this library"
                       " exists for and which this deployment does not have"),
    LibraryEntry("infer", "ollama", "ollama/ollama",
                 "local model management and an API server",
                 status="image_prepared",
                 notes="the python package is only a client, and it versions separately: client"
                       " 0.6.3 locked to 12 hashed wheels against python@sha256:78387bc3, server"
                       " v0.40.13 shipped as a 1.5GB tar.zst that is not a wheel -- the tgi row"
                       " states the general form of that split and this row does not restate it. With the server"
                       " binary added to the image the whole thing ran with no network at all:"
                       " `ollama create` built a model from a local GGUF through a Modelfile, so"
                       " nothing was pulled from ollama's registry, and the locked client listed"
                       " it, read its details (qwen2, 630.17M, Q4_K_M) and chatted twice with"
                       " correct answers in 1.45s. Embeddings answer 501 unless the server is"
                       " started with --embeddings"
                       " (docs/evidence/2026-10-31-library-locks.json)"
                       ". An image carrying that server binary under /opt/ollama is now pushed"
                       " digest-pinned and checked through ExistingFrameworkImageSpec, and the"
                       " whole run above was repeated inside that exact digest with no network at"
                       " all (docs/evidence/2026-10-31-framework-images-pushed.json). On 2026-11-04 both"
                       " of its input routes were measured inside that digest"
                       " (adpsmoke-ollamaprobe-20261104-124857-38787039, Succeeded) and both are closed"
                       " here, while the server itself is not the problem at all: /opt/ollama/bin/ollama"
                       " serve came up with no network, reported version 0.40.13, discovered a cpu"
                       " inference device of 48.0 GiB and answered /api/version and /api/tags. The GGUF"
                       " route the lock used is closed because no .gguf file exists anywhere on this"
                       " deployment any more. The safetensors route, which would not have needed one, got"
                       " further than expected and then stopped on something the image lacks rather than"
                       " something ollama lacks: ollama create with FROM pointing at the real Qwen3 4B"
                       " checkpoint printed importing safetensors model and then Error: MLX runtime is not"
                       " available: failed to load MLX dynamic library, having searched"
                       " /opt/ollama/lib/ollama and three build paths. So 0.40.13 ships a safetensors"
                       " importer that needs an MLX runtime library this pushed image does not carry."
                       " Either gate is one operator action away and neither is in this platform's"
                       " contract: a GGUF on the shared storage, or that library added to the image. Worth"
                       " knowing before either is done: ollama is a model manager plus an API server, so"
                       " the contract it fits is the managed model service"
                       " (driver_services.contract.ManagedModelService) rather than the batch inference"
                       " one. What that would take is an open question rather than the blocker an earlier"
                       " version of this note claimed: it said the contract reads max_model_len off the"
                       " OpenAI model card and ollama does not carry one, which misreads the contract."
                       " ManagedModelService.endpoint_serves is abstract, and its docstring says that"
                       " OpenAI's /v1/models has no context field so confirming the bound is the"
                       " library's own -- the vLLM and SGLang implementations happen to agree on"
                       " max_model_len and the SGLang note already says that agreement is a fact about"
                       " those two libraries rather than a guarantee. So the real item is that an ollama"
                       " implementation would have to find its own way to prove the context bound it was"
                       " given, which is a design question for whoever writes it"),
    LibraryEntry("infer", "triton_server", "triton-inference-server/server",
                 "general serving layer hosting several execution backends",
                 notes="Availability is NOT the blocker, which was checked here rather than "
                       "assumed: nvcr.io/nvidia/tritonserver:25.09-py3 is anonymously "
                       "pullable from this network. The registry answers 401 on /v2/ as "
                       "usual, grants an anonymous token for "
                       "repository:nvidia/tritonserver:pull, and then serves the manifest "
                       "list at digest "
                       "sha256:05b001c591ca8c48630e17d90e2248fa7fa503428e245cfa1ba00be76bef0403 "
                       "for amd64 and arm64 -- no NGC credentials involved. What is missing "
                       "is that nobody has derived and pushed a digest-pinned image from it, "
                       "which is the image-push lane, the same one tensorrt_llm waits on"),
    LibraryEntry("infer", "ray_serve", "ray-project/ray",
                 "distributed serving: composition, scaling, inference pipelines",
                 status="library_locked",
                 notes="ray 2.59.0 locked to a single hashed wheel against the digest-pinned "
                       "GPU base, because that base already carries the starlette, fastapi "
                       "and uvicorn that ray[serve] would otherwise pull; on one H200 a Serve "
                       "deployment placed a GPU actor, loaded the real 14B Qwen3 checkpoint "
                       "and answered six sequential HTTP requests at 34.9 output tokens/s, "
                       "which is transformers' speed inside the actor rather than an engine "
                       "comparison. No autoscaling and no multi-node placement were exercised "
                       "(docs/evidence/2026-10-31-library-locks.json). Re-checked on 2026-11-04: the "
                       "block is the image-push lane and nothing else. There is no ray_serve record in "
                       "docs/evidence/2026-10-31-framework-images-pushed.json, and examples/framework_images "
                       "carries resolve_ray_serve.json -- a resolve descriptor naming one package and an "
                       "output directory -- with no image descriptor beside it, so there is no digest for a "
                       "lease to name and nothing for an adapter configuration to point at. The result this "
                       "row rests on was one H200, and the shared GPU pool refuses gpu=0, so there is no "
                       "cheap probe of this one either. An adapter written before that image exists could "
                       "be contract-tested and never driven, which is the one thing this catalog exists to "
                       "stop"),
    LibraryEntry("infer", "tgi", "huggingface/text-generation-inference",
                 "model serving",
                 status="smoke_verified", entrypoint="multivac_rsi.inferencers.tgi:TgiBatchAdapter",
                 notes="the archived upstream is not the obstacle this row used to claim it was."
                       " Hugging Face still publishes the container and it is reachable from here:"
                       " the amd64 manifest of 3.3.4 resolves to"
                       " ghcr.io/huggingface/text-generation-inference@sha256:"
                       "6d9a534ccce274fdbcc3b8a78ca9e98d2b29d72ce14db6b96ad69863703a3804,"
                       " so the prebuilt route that carried deepspeed, browsergym and ollama"
                       " applies unchanged -- ExistingFrameworkImageSpec takes a digest-pinned"
                       " image someone else built. What is missing is a real serving result. TGI"
                       " exists to serve on a GPU, no GPU unit was in this session's scope, and"
                       " its CPU path is unverified here, so the next step is one lease and one"
                       " request answered rather than any packaging decision. Re-verified on 2026-11-04"
                       " from the control host through the site egress proxy, because a digest is a claim"
                       " that expires: the OCI index for 3.3.4 still answers 200 and its one linux/amd64"
                       " manifest is byte-identical to the digest above. So descriptor_only is not this"
                       " row's finished state -- unlike fsdp it is a published artifact this machine can"
                       " reach, and the only thing between it and image_prepared is a push. What comes"
                       " after that is a GPU lease: TGI is written to serve on a GPU and nothing here has"
                       " measured its CPU path. One design item to settle before an adapter rather than"
                       " during: TGI is a server, so the contract it fits is the managed model service"
                       " rather than batch inference, and ManagedModelService.endpoint_serves is abstract"
                       " on purpose -- confirming the context bound is each library's own, so a TGI"
                       " implementation has to supply a way of proving the bound it was given."
                       " Then, later the same day, an attempt to prepare it found that two sentences above"
                       " are wrong, including the one added that morning. \"Reachable from here\" is true"
                       " of the control host and false of the unit that matters: the manifest resolves"
                       " from the control host because that host has the site egress proxy, while the pull"
                       " is done by the cluster node, which has no route to ghcr at all. Measured, gpu=0"
                       " so no card was involved, job adpsmoke-tgipull-20261104-133128-89054414: the node"
                       " answered ErrImagePull and then ImagePullBackOff, with failed to resolve reference"
                       " ... dial tcp 203.0.113.1:443: i/o timeout, and it sat in that back-off for"
                       " about eleven minutes until it was stopped. So the prebuilt route does NOT apply"
                       " unchanged, and the reason is specific rather than general:"
                       " ExistingFrameworkImageSpec takes a digest and probes it -- it never pushes or"
                       " pulls anything on the platform's behalf -- so the digest it is given has to be"
                       " one the cluster can already pull, and deepspeed, browsergym and ollama satisfied"
                       " that because their images were put in the operator's own registry, which the"
                       " node can reach. TGI's is on ghcr, which it cannot. The missing step is therefore"
                       " a mirror of this digest into the operator's registry, and it cannot be taken from"
                       " this host: docker is installed but its daemon socket is permission denied, and"
                       " skopeo, crane, buildah, podman, nerdctl and img are all absent. The sentence"
                       " added that morning -- that the only thing between this row and image_prepared is"
                       " a push -- is wrong twice over: there is no push in this lane, and the mirror that"
                       " stands in for one is exactly the part that is blocked. The next step is not one"
                       " lease and one request answered; it is a packaging decision for the operator,"
                       " either registry push access on a machine with a working docker or node egress to"
                       " ghcr. Only after that does the GPU lease this row still needs become the next"
                       " thing"
                       " . Then, later the same day, the mirror was taken from this host after all, so the"
                       " sentence above that it cannot be is withdrawn. Bare docker is permission denied, but"
                       " `sudo -n docker` is the form this repository's own image lane already passes"
                       " (--docker-command 'sudo -n docker'), and it works here: 26.1.3, 157 images. The pull"
                       " was measured rather than estimated -- 9.1GB compressed over 32 layers, 17GB on disk,"
                       " about five and a quarter minutes, with the largest layer checked mid-pull to be still"
                       " advancing (2.51 -> 2.66GB) because an aggregate byte count keeps climbing while one"
                       " layer stalls. An earlier 1.8MB/s figure from a single 90-second window of that same"
                       " pull was out by sevenfold, which is the one-sample extrapolation this catalog"
                       " criticises elsewhere. The push produced a DIFFERENT digest,"
                       " sha256:58ad6b9e47e5540dddef534d18ba042d0a794dc6f7810c0ae6d9a49d5c23713d, because the"
                       " source is an OCI index and docker rewrote the manifest on the way through: the same"
                       " content under a different string, and only the mirrored one can be handed to a lease."
                       " prepare then verified that digest as kind=prebuilt"
                       " (examples/framework_images/pjlab_tgi_334.json), reading all five package versions"
                       " back out of it and running the launcher's own --version inside it. The evidence is in"
                       " docs/evidence/2026-11-04-mirrored-images.json and deliberately not in the"
                       " pushed-images record: entries there carry locked_wheels and a requirements_sha256"
                       " that tests require to be real, and a mirror has neither, because nothing was"
                       " resolved, locked or built. One line worth keeping about the conflation above, since"
                       " it is easy to repeat: the careful thing I did was measuring the wrong machine. Two"
                       " version numbers belong to this row and they are not the same thing. The product is"
                       " text-generation-launcher 3.3.4 -- the router, what upstream calls a release, and the"
                       " right headline for this row -- while the only pip distribution in the image is"
                       " text-generation-server 2.0.5.dev0, the shard worker, and that is what the descriptor"
                       " and the receipt pin because importlib.metadata is what a worker can check. The"
                       " general form, which the ollama row points at rather than restating: a library's"
                       " pip-distribution identity and its product version are independent, the platform can"
                       " only pin the former, and a row reporting one as the other will look wrong to anyone"
                       " holding the artifact. They differ here because TGI's version belongs to the"
                       " container: the router is Rust and is never published to an index, so the one"
                       " distribution's version moves on its own schedule. Driven for real on 2026-11-04 by job"
                       " adpsmoke-tgi-20261104-161003-b4ef5c-3868637 (8"
                       " items in one lease, 146 prompt and 109 completion tokens, 276s wall, greedy decoding,"
                       " first answer <Paris>) through multivac_rsi.inferencers.tgi:TgiBatchAdapter, a batch"
                       " adapter registered in the inference registry. What it deliberately is not is an"
                       " implementation of ManagedModelService. The design item above -- that TGI is a server,"
                       " so the contract it fits is the managed model service -- is still true about TGI and"
                       " was still not the thing to build: that contract has two implementations, managed-vllm"
                       " and managed-sglang, and neither has ever been launched on this cluster, so a third"
                       " would have added a second unexercised thing rather than exercising the contract. The"
                       " managed path stays unexercised and this row does not pretend otherwise. The adapter"
                       " does start a server, because TGI ships no Python API at all -- the router is Rust and"
                       " the image's one distribution is the shard worker -- so it is the sglang and lmdeploy"
                       " shape differing only in that the engine is addressed over loopback HTTP instead of in"
                       " process, which is a property of TGI rather than a preference. Four things were read"
                       " off a running instance rather than from documentation, and each is now a test:"
                       " details.prefill comes back empty with details:true alone and needs"
                       " decoder_input_details:true as well, which is what makes the prompt-token alignment"
                       " check possible at all; /health answers 200 with an empty body, so readiness is a"
                       " status check and nothing is parsed from it; the launcher dies at exec with"
                       " 'libpython3.11.so.1.0: cannot open shared object file' unless it is given the"
                       " LD_LIBRARY_PATH its own image declares, because the platform runs the worker's argv"
                       " over ssh into the pod and an ssh session carries none of the image's ENV -- which is"
                       " configuration, so it lives in the fragment's server_env, and is also why the"
                       " interpreter cannot be discovered here; and that interpreter is"
                       " /usr/src/.venv/bin/python3, the fourth distinct place a worker interpreter has had to"
                       " be found across the images this work has leased, after /usr/local/bin/python,"
                       " /workspace/mount_space/<venv>/bin/python and /usr/local/bin/python3.12, which is the"
                       " argument for worker_python being configured per image rather than discovered. Cost"
                       " worth recording: one GPU lease was spent on a probe bug of mine, which ran json.loads"
                       " over /health's empty body, had the error swallowed by its own retry loop, and"
                       " reported a server that had logged Connected thirty seconds in as unreachable for five"
                       " and a half minutes; the loopback explanation I reached for first was falsified by a"
                       " separate probe that bound 127.0.0.1 and got 200"),
    # -- evaluation, upstream ---------------------------------------------
    LibraryEntry("eval", "lm_eval_harness", "EleutherAI/lm-evaluation-harness",
                 "standard reproducible LLM benchmarks",
                 status="smoke_verified", entrypoint="registered:multivac_rsi.evaluation_adapters:lm_eval_harness",
                 notes="0.4.13 image prepared with 18 hash-locked wheels (plus a 69-wheel CPU image for "
                       "endpoint evaluations); scored a frozen checkpoint on native ARC Easy test/2. "
                       "The adapter never imports lm_eval: the image supplies it"),
    LibraryEntry("eval", "opencompass", "open-compass/OpenCompass",
                 "many-model, many-dataset capability evaluation",
                 status="smoke_verified",
                 entrypoint="registered:multivac_rsi.evaluation_adapters:opencompass",
                 notes="0.5.4 locked to 123 hashed wheels against python@sha256:78387bc3; it needs"
                       " pyarrow<18, because it caps numpy below 2.0 while pyarrow 18 and later need"
                       " numpy 2 at run time without declaring it. Also the evaluation side DARE"
                       " depends on (docs/evidence/2026-10-31-library-locks.json)"
                       ". Image built and pushed by digest to the operator's own repository on"
                       " 2026-10-31, and prepare read every one of its package versions back out"
                       " of the pushed image before accepting it"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json)"
                       ". Adapter drives the library inside that image and reproduced the lock's"
                       " own number on 2026-11-04: score 100.00 over the same five-item dataset,"
                       " 31.9s, through inference, think-tag post-processing, exact-match scoring"
                       " and the summary table (artifacts/adapter-smoke/opencompass.json)"
                       ". Two things about it are unlike the other eval bridges. Its config is"
                       " Python, loaded by mmengine, which parses the module rather than running"
                       " it and refuses any with block whose context manager is not read_base --"
                       " so the config cannot read a sidecar and the configured values go in as a"
                       " single JSON literal, checked by parsing the rendered file back and"
                       " comparing. And its work directory is not where the results are: the"
                       " library appends a clock-named component of its own and the summarizer"
                       " adds a second, so the summary is found by searching"),
    LibraryEntry("eval", "evalscope", "modelscope/evalscope",
                 "LLM and VLM capability, custom evaluation and performance testing",
                 status="smoke_verified",
                 entrypoint="registered:multivac_rsi.evaluation_adapters:evalscope",
                 notes="1.14.1 locked to 112 hashed wheels against python@sha256:78387bc3 and"
                       " installed offline from them; image built and pushed by digest to the"
                       " operator's own repository on 2026-10-31, and prepare read every one of"
                       " its package versions back out of the pushed image before accepting it"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json)"
                       ". Adapter drives the library's own openai_api eval type inside that image"
                       " and keeps the endpoint key out of argv by passing an empty --api-key and"
                       " exporting EVALSCOPE_API_KEY; general_qa over the configured endpoint"
                       " scored three rows on 2026-11-04 and the library's own primary metric,"
                       " Rouge-L recall, read 0.3333"
                       " (artifacts/adapter-smoke/evalscope.json)"
                       ". Two corrections to the lock record came out of that smoke: the eval type"
                       " is openai_api, not the server the lock names, which 1.14.1 does not"
                       " define at all; and BLEU reports a clean 0.0 inside the offline image"
                       " because NLTK cannot fetch punkt_tab, so the adapter moves a metric the"
                       " library recorded an error for out of the metrics and into the receipt"
                       " metadata rather than passing its zero off as a score"),
    LibraryEntry("eval", "lighteval", "huggingface/lighteval",
                 "LLM evaluation across several backends",
                 status="smoke_verified", entrypoint="registered:multivac_rsi.evaluation_adapters:lighteval",
                 notes="0.13.0 locked to 151 hashed wheels against python@sha256:78387bc3, and it took six"
                       " constraints to get there -- the last one, xxhash==3.5.0, is what makes it able to finish at"
                       " all: its detail logger hashes a str with xxhash.xxh64 on the main path, and python-xxhash"
                       " 4.0 stopped accepting str. With that pinned, gsm8k over the configured endpoint through"
                       " litellm scored extractive_match 1.0 on four samples in 54.7s, exit 0. The image also needs a"
                       " git binary (or GIT_PYTHON_REFRESH=quiet) and, to build its task registry at all, network:"
                       " one of the 646 default tasks downloads tinyBenchmarks.pkl from GitHub at import time"
                       " (docs/evidence/2026-10-31-library-locks.json). Image built and pushed by digest to the"
                       " operator's own repository on 2026-10-31, and prepare read every one of its package versions"
                       " back out of the pushed image before accepting it"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json). An evaluation adapter plugin now"
                       " exists (multivac_rsi_evals_frameworks.lighteval:LightevalAdapter), registered by the"
                       " multivac-rsi-evals-frameworks distribution as both an evaluation and an evaluation_backend, so a run"
                       " configuration can select it by name. It drives the endpoint backend, so what it measures is"
                       " not a checkpoint: lighteval asks a served OpenAI-compatible model the benchmark's questions"
                       " and scores the answers with the task's own metric. That weakens one guarantee and the bridge"
                       " says so rather than implying otherwise -- the fingerprint is the configured one, as in the"
                       " other command-line bridges, and the served model's model_name, base_url and provider are"
                       " RECORDED in the receipt metadata rather than folded into a computed protocol fingerprint the"
                       " way deepeval's and ragas's judges are. model_name and base_url are required so that field"
                       " can never be empty, which makes a score attributable after the fact but not pinned: moving"
                       " the endpoint does not move the fingerprint. A candidate path is optional, since an endpoint"
                       " evaluation has no local artefact to hash, and is checked against the frozen submission when"
                       " one is given. Four 0.13.0 facts are encoded, each read from the wheel or this library's own"
                       " lock: --model-args is a comma-separated key=value string, rendered through the same"
                       " validated helper lmms-eval's bridge uses, so a value holding a comma or an equals sign is"
                       " refused rather than mis-split (the library also accepts a config file in that position,"
                       " which is the way to carry such a value, and is deliberately not offered because the comma"
                       " form is what the lock measured); task names in 0.13.0 are bare, or a task name joined to a"
                       " fewshot count by a single separator character, and the older four-part"
                       " suite-task-fewshot-truncate form is refused; save_details is refused outright because it"
                       " needs a git binary through GitPython and the image has none, and for the same reason"
                       " GIT_PYTHON_REFRESH=quiet is set by default and overridable, since GitPython refuses to"
                       " import without git and lighteval imports it on the main path; and the aggregated result"
                       " lands at <output_dir>/results/<model_name>/results_<ISO timestamp>.json, both components"
                       " chosen by the library. The publishing options (push_to_hub, push_to_tensorboard,"
                       " results_org, wandb, public_run) are refused, because this bridge writes a platform receipt"
                       " and publishes nothing. On 2026-11-04 it was driven against a real served model from inside"
                       " the pushed image: one CPU lease (gpu=0, 4 CPU), exit 0 in 118.8s, job"
                       " adpsmoke-lighteval-20261104-131821-7c4484, extractive_match 0.75 with lighteval's own stderr"
                       " 0.25 over 4 gsm8k samples. That is NOT the lock's 1.0 on the same task and samples, and no"
                       " reproduction is claimed: 3-of-4 against 4-of-4 is indistinguishable at this sample count,"
                       " and what the smoke establishes is that the adapter drives the library and gets its real"
                       " metric out, not that the number is stable. xxhash read back as 3.5.0, which this run is"
                       " precisely what exercises: 0.13.0's details logger calls xxhash.xxh64() on a str on the main"
                       " path and 4.x refuses a str, failing only after the model has answered every sample. Metric"
                       " keys are the library's own, so the key keeps whatever fewshot suffix the configuration gave"
                       " the task and an 'all' aggregate row comes with it; renaming them is how a number stops being"
                       " comparable to the library's output. One limit a configuration cannot fix: constructing"
                       " lighteval's task registry imports all 646 default task modules and at least one downloads a"
                       " file at import time, so this bridge is for a lease with the egress proxy, not an air-gapped"
                       " one. tests/test_lighteval_adapter.py covers the contract with a stub lighteval on the"
                       " worker's PYTHONPATH that writes the library's own nested clock-named layout and scores from"
                       " the model args, so a mis-rendered --model-args shows up as the wrong number (31 tests)"
                       " (artifacts/adapter-smoke/lighteval.json)."),
    LibraryEntry("eval", "inspect_ai", "UKGovernmentBEIS/inspect_ai",
                 "custom LLM and agent evaluation with tool use and multi-turn tasks",
                 status="smoke_verified", entrypoint="registered:multivac_rsi.evaluation_adapters:inspect_ai",
                 notes="trusted native task accepts a frozen policy file; real tool and image smokes and "
                       "an Agent-owned two-round policy loop verified; official benchmarks and "
                       "Compute-backed isolation remain unverified"),
    LibraryEntry("eval", "vlmevalkit", "open-compass/VLMEvalKit",
                 "multimodal benchmark evaluation",
                 status="adapter_unverified",
                 entrypoint="registered:multivac_rsi.evaluation_adapters:vlmevalkit",
                 notes="Built from open-compass/VLMEvalKit at commit e6fcedaf inside the "
                       "digest-pinned base; its setup.py says 0.1.0 for every commit, so the "
                       "commit is the identity. 73 hashed wheels install offline in 17s, plus "
                       "one correction: its requirements.txt asks for 'rouge' while its code "
                       "imports 'rouge_score', a different distribution, so a faithful "
                       "resolution of its declared deps cannot satisfy its imports. On one "
                       "H200 it inferred 300 real MMBench dev EN rows with "
                       "Qwen2.5-VL-3B-Instruct in 91s through its own Qwen2VLChat class. No "
                       "accuracy number came out of it and none is claimed: its rule-based "
                       "exact_matching extractor wrote an empty table because only 3 of 300 "
                       "predictions are a bare letter, and left alone it goes to "
                       "api.openai.com for an LLM judge and stalls "
                       "(docs/evidence/2026-10-31-library-locks.json)"
                       ". The judge decision was taken on 2026-11-04 -- a reachable "
                       "OpenAI-compatible judge, named through --judge with its root through "
                       "--judge-base-url -- and the adapter here implements it with the judge "
                       "inside the protocol fingerprint, because the judge model decides the "
                       "number. 48 tests cover the contract against a stub standing where "
                       "run.py stands. It is adapter_unverified rather than smoke_verified "
                       "because it has never been driven: this is the one eval row with no "
                       "pushed image, and its locked wheels, the subject checkpoint and the "
                       "benchmark TSV are all absent from storage too, so a real run means "
                       "re-resolving the lock, building and pushing an image, and one GPU "
                       "lease - not the single cheap CPU lease the endpoint-scored rows need "
                       "(docs/evidence/2026-11-04-adapters-eval.json)"),
    LibraryEntry("eval", "lmms_eval", "EvolvingLMMs-Lab/lmms-eval",
                 "text, image, video and audio task evaluation",
                 status="smoke_verified",
                 entrypoint="registered:multivac_rsi.evaluation_adapters:lmms_eval",
                 notes="0.7.4 locked to 48 hashed wheels that install offline in 12s. On one "
                       "H200 it scored Qwen2.5-VL-3B-Instruct on AI2D at exact_match 0.825 "
                       "(stderr 0.0608) over 40 of that split's 3088 questions, through its "
                       "own qwen2_5_vl class and its own rule-based flexible-extract -- no "
                       "judge model. That is one of the 58 task groups it ships and 40 of "
                       "3088 questions, so it says nothing about the rest of its benchmark "
                       "set. The task config had to be copied and repointed at the parquet "
                       "shards on disk, because this base's datasets raises "
                       "OfflineModeIsEnabled instead of using its cache, so an unmodified "
                       "task will not run offline here "
                       "(docs/evidence/2026-10-31-library-locks.json). "
                       "An evaluation adapter plugin now exists (multivac_rsi_evals_frameworks.lmms_eval:LmmsEvalAdapter), "
                       "registered by the multivac-rsi-evals-frameworks distribution as both an evaluation and an evaluation_backend "
                       "beside lm_eval_harness, inspect_ai and deepeval, so a run configuration can select it by name. "
                       "It is a separate module and not a subclass of the lm-evaluation-harness bridge, because five "
                       "differences in lmms-eval 0.7.4's command line are load-bearing and each was read out of the "
                       "wheel rather than inherited: --model_args and --gen_kwargs are comma-separated key=value "
                       "strings and not JSON, so a value holding a comma or an equals sign is refused outright because "
                       "the parser splits on both and there is no escape; --apply_chat_template is store_true and "
                       "takes no template name, which the text harness does accept, so a name there would be read as "
                       "the next positional argument; there is no --samples at all, so a configuration naming document "
                       "indices is refused with that said rather than having the option silently dropped (limit and "
                       "offset are how a window is chosen); and the aggregated result lands at "
                       "<output_path>/<model_name_sanitized>/<datetime>_results.json, both components chosen by the "
                       "library, so the results*.json glob that finds the text harness's output matches nothing here. "
                       "include_path plus include_path_sha256 is how a run names the copied offline task this base "
                       "requires, and the digest is checked before the library starts and again after it finishes, so "
                       "the task cannot drift mid-run. tests/test_lmms_eval_adapter.py covers the contract with a stub "
                       "lmms_eval on the worker's PYTHONPATH -- a stub that writes the library's own nested "
                       "clock-named output layout and scores from the checkpoint's real contents, so a mis-rendered "
                       "--model_args shows up as the wrong number (37 tests). On 2026-11-04 it was driven against the "
                       "real library on one H200 and reproduced the lock's own number exactly: exact_match 0.825, "
                       "stderr 0.0608 over 40 of AI2D test's 3088 questions, exit 0 in 41.2s, job "
                       "adpsmoke-lmms-eval-20261104-124140-ef93a9. The lock ran the CLI by hand; this went through "
                       "default_evaluation_registry() and evaluation_adapter_from_config, and the score was read out "
                       "of lmms-eval's own aggregated results file rather than computed here. The assets had to be "
                       "refetched first, because the lock's copies were collected afterwards, and the two AI2D shards "
                       "came back at 62,292,686 and 77,173,738 bytes -- identical to the lock's record, so it is the "
                       "same data. Three things went wrong first and none could have been found by a contract test, "
                       "because the stub never imports a task and never loads a checkpoint. A gpu=0 probe on the same "
                       "image caught the cheapest one before any card was taken: qwen2_5_vl ends __init__ with assert "
                       "kwargs == {}, so every model_args key has to be one it declares and dtype is not one. The "
                       "first H200 lease was spent on a path: the copied task recorded the build host's shard paths "
                       "rather than the lease's, and the library failed deep inside its own dataset download as "
                       "tenacity.RetryError[... FileNotFoundError], which names no path. And the task-source digest "
                       "was taken over everything under include_path, but lmms-eval imports the task's utils.py from "
                       "there, so CPython wrote __pycache__ into the directory mid-run and the adapter refused the run "
                       "it had itself started, reporting a drift that had not happened; task_source_digest() now "
                       "hashes the files a human wrote and skips bytecode (artifacts/adapter-smoke/lmms_eval.json). "
                       "What it does not show: 40 of 3088 questions on one of the 58 task groups the wheel ships, with "
                       "the library installed over the egress proxy rather than from the hash-locked wheelhouse -- the "
                       "offline hash-locked install is what the lock already proved."),
    LibraryEntry("eval", "harbor", "harbor",
                 "agent environment evaluation: task execution, trajectories, acceptance",
                 status="implemented", entrypoint="registered:multivac_rsi.task_evaluations:harbor-weights",
                 notes="runs the AIME26 weights task; the agent loop and its proxy run on the control host"),
    LibraryEntry("eval", "ragas", "explodinggradients/ragas",
                 "retrieval, answer and pipeline quality for RAG applications",
                 status="smoke_verified", entrypoint="registered:multivac_rsi.evaluation_adapters:ragas",
                 notes="0.4.3 locked to 93 hashed wheels against python@sha256:78387bc3, with"
                       " langchain-community held below 0.4 because 0.4.2 removed what"
                       " ragas/llms/base.py imports; Faithfulness over the configured endpoint"
                       " scored 1.0 against 0.0 in 12.7s"
                       " (docs/evidence/2026-10-31-library-locks.json)"
                       ". Image built and pushed by digest to the operator's own repository on"
                       " 2026-10-31, and prepare read every one of its package versions back out"
                       " of the pushed image before accepting it"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json). "
                       "An evaluation adapter plugin now exists (multivac_rsi_evals_frameworks.ragas:RagasAdapter), registered"
                       " by the multivac-rsi-evals-frameworks distribution as both an evaluation and an evaluation_backend, so a run"
                       " configuration can select it by name. It is deliberately DeepEval's near-twin in shape -- the"
                       " candidate is a frozen case file rather than a checkpoint, and the real model the result"
                       " depends on is the judge endpoint -- and two of DeepEval's three refusals carry over"
                       " unchanged: api_key in the target is refused outright, because the target is written into the"
                       " run directory as evaluation_target.json and a key there would be a key on disk in the run"
                       " tree; and the threshold plus the judge's model, base_url and provider are all in the"
                       " protocol fingerprint, because moving the threshold moves which answers count as passing and"
                       " a score from one judge is not a score from another. The third refusal INVERTS, and that is"
                       " the one real contract difference between the two bridges: DeepEval refuses the metrics that"
                       " also need retrieval context on the ground that they are a different input contract, but for"
                       " Faithfulness that contract IS the metric, so retrieved_contexts is required rather than"
                       " refused and a case without a nonempty one is refused -- a faithfulness score against nothing"
                       " is not a score. A case here is {id, user_input, response, retrieved_contexts}. Two things"
                       " were read out of the wheel rather than assumed from the sibling: Faithfulness.ascore is a"
                       " coroutine with no sync entry point, so the worker drives it with asyncio.run and reads"
                       " MetricResult.value; and the judge is built by ragas.llms.base.llm_factory(model,"
                       " provider=..., client=AsyncOpenAI(...)) with the configured generation kwargs passed through."
                       " One thing to know before blaming a number: the judge has to be able to produce structured"
                       " output, because Faithfulness breaks the response into atomic statements and runs an NLI"
                       " check over each, so a judge that cannot do that fails inside the library rather than scoring"
                       " badly. On 2026-11-04 the adapter was driven against the real judge from inside the pushed"
                       " image and reproduced the lock's own pair exactly: the grounded answer 1.0 and the answer"
                       " that invents a date and a city 0.0, so faithfulness_mean 0.5, faithfulness_min 0.0,"
                       " faithfulness_pass_rate 0.5 and cases_scored 2.0. One CPU lease (gpu=0, 4 CPU), Python"
                       " 3.12.14, exit 0 in 16.8s, job adpsmoke-ragas-20261104-130455-5afef8 -- first attempt and no"
                       " defects found, because the lease shape was already settled by deepeval. langchain-community"
                       " read back as 0.3.31, which is the pin that matters: at 0.4.2 the install succeeds and"
                       " `import ragas.evaluation` then raises ModuleNotFoundError on"
                       " langchain_community.chat_models.vertexai, so the worker's own dependency check is what would"
                       " catch an image off it. tests/test_ragas_evaluation.py covers the contract with stub ragas"
                       " and openai packages on the worker's PYTHONPATH -- stubs that score from the case rather than"
                       " returning a constant, so a response paired with the wrong context shows up as the wrong"
                       " number (30 tests). What it does not show: one metric, two cases, and no embedding-based"
                       " metric, because the configured endpoint has not been asked for an embedding model"
                       " (artifacts/adapter-smoke/ragas.json)."),
    LibraryEntry("eval", "deepeval", "confident-ai/deepeval",
                 "metrics, test cases and regression tests for LLM applications and agents",
                 status="smoke_verified", entrypoint="registered:multivac_rsi.evaluation_adapters:deepeval",
                 notes="4.3.2 locked to 66 hashed wheels against python@sha256:78387bc3 and installed "
                       "offline from them; AnswerRelevancyMetric scored 1.00/0.00 over the configured "
                       "endpoint in 14.3s (docs/evidence/2026-10-31-library-locks.json). Image built and "
                       "pushed by digest on 2026-10-31, and prepare read every one of its package versions "
                       "back out of the pushed image before accepting it "
                       "(docs/evidence/2026-10-31-framework-images-pushed.json). An evaluation adapter "
                       "plugin now exists, registered by the multivac-rsi-evals-frameworks distribution as both an "
                       "evaluation and an evaluation_backend beside lm_eval_harness and inspect_ai, so a "
                       "run configuration can select it by name. What it scores is not a checkpoint: "
                       "DeepEval's metrics judge answers, so the candidate is the frozen file of cases -- "
                       "{'cases': [{id, input, actual_output}]} -- and the real model the result depends "
                       "on is the judge endpoint. The library is never imported by the bridge: "
                       "evaluator_runtime.python is the interpreter its prepared image supplies and the "
                       "worker is handed to it with -c, which is why the worker re-checks the dependency "
                       "versions itself instead of trusting the configuration that named them. Three "
                       "refusals are its own. api_key in the target is refused outright, because the "
                       "target is written into the run directory as evaluation_target.json and a key "
                       "there would be a key on disk in the run tree; the configuration names an "
                       "environment variable and the Host is checked for it before the library runs. "
                       "threshold is in the protocol fingerprint, because moving it moves which answers "
                       "count as passing. The judge's model and base_url are in it too, because a score "
                       "from one judge is not a score from another. On 2026-11-04 the adapter was driven "
                       "against the real judge endpoint from inside its own pushed image, which is what "
                       "it had been waiting for: job adpsmoke-deepeval-20261104-115903-11aa49, one CPU "
                       "lease (gpu=0, 4 CPU) in the deepeval 4.3.2 image, Python 3.12.14, exit 0 in "
                       "23.7s. The path is the one a run configuration takes and not a direct "
                       "construction -- default_evaluation_registry() then evaluation_adapter_from_config, "
                       "which returned a DeepEvalAdapter -- and the judge is deepseek-v4.1-flash over the "
                       "configured endpoint with max_tokens 8192, because it is a reasoning model and a "
                       "default budget is spent on reasoning tokens before an answer appears. Over two "
                       "cases, one answer relevant to the question and one not, AnswerRelevancyMetric "
                       "returned 1.0 and 0.0, each with its reason, so answer_relevancy_mean 0.5, "
                       "answer_relevancy_min 0.0, answer_relevancy_pass_rate 0.5 and cases_scored 2.0. "
                       "That reproduces the separation the library lock measured, now through the "
                       "adapter rather than by hand. The receipt's model_fingerprint is the candidate "
                       "digest the frozen-submission check compared against, and project_feedback "
                       "narrowed the four metrics to the one the policy named "
                       "(artifacts/adapter-smoke/deepeval.json). Two things the smoke did not cover: only "
                       "AnswerRelevancyMetric, and two cases -- it shows the adapter drives the library "
                       "and the judge, not that any benchmark was measured. What is also exercised, "
                       "without a judge, is its contract: the configuration refusals, the "
                       "candidate identity check against the frozen submission, the worker's own "
                       "dependency check and one score end to end through CommandEvaluationAdapter with a "
                       "stub on the worker's PYTHONPATH -- a stub that scores from the answer rather than "
                       "returning a constant, so a row-pairing mistake shows up as the wrong score "
                       "(tests/test_deepeval_evaluation.py, 29 tests). The judge endpoint run that made "
                       "this smoke_verified needed a lease in the prepared image, because the 66 wheels are "
                       "cp312 and this control host has only Python 3.10, so there is nowhere on it the "
                       "library can be installed -- and because CommandEvaluationAdapter.score runs the "
                       "evaluator as a local subprocess, the adapter process itself has to be the thing "
                       "inside the image. That is the shape every endpoint-scored evaluation row shares"),
    LibraryEntry("eval", "promptfoo", "promptfoo/promptfoo",
                 "configured comparison, regression and red-teaming of prompts, RAG and agents",
                 status="smoke_verified",
                 entrypoint="registered:multivac_rsi.evaluation_adapters:promptfoo",
                 notes="0.125.1 locked to a 683-entry npm package-lock.json, 682 of whose entries"
                       " carry an integrity hash -- it is a Node tool, so the lock is npm's and"
                       " not pip's, and the one entry without a hash is the root project itself."
                       " From a populated cache it installed with no network at all,"
                       " `npm ci --offline` placing 620 packages in 10s, and then graded a real"
                       " eval over the configured endpoint: two cases, promptfoo's own `contains`"
                       " assertions, 2 passed, 0 failed, 0 errors, 75 tokens, 1.8s. Two of its"
                       " needs pip cannot meet: Node >= 22.22.0, which this base's distribution"
                       " does not package -- Debian 13 ships 20.19.2, and promptfoo 0.120.0 is"
                       " the newest release that still accepts it. An earlier version of this"
                       " note named a second: a C++ toolchain for better-sqlite3, whose prebuilt"
                       " binary the proxy would not deliver. That is withdrawn and the reason is"
                       " measured: better-sqlite3 does not appear in this lock at all -- 0.125.1"
                       " stores through @libsql -- and all six native modules arrive as prebuilt"
                       " platform packages, so an image built with no compiler installs the same"
                       " lock and runs the same eval, at 890MB against 1.23GB with"
                       " build-essential. What kept it short of image_prepared was the third"
                       " thing, and it was the platform's own: FrameworkImageSpec and"
                       " ExistingFrameworkImageSpec identified a library by pip distribution"
                       " version, which `prepare` read back with importlib.metadata, and an npm"
                       " tool has no such version to read"
                       " (docs/evidence/2026-10-31-library-locks.json)"
                       ". Both halves of that were fixed on 2026-11-11 and the image exists:"
                       " a package may name the command that prints its version, and -- found"
                       " while writing this descriptor -- a spec whose every version is read by"
                       " command needs no interpreter at all, because this image is a Node image"
                       " and `command -v python3` in it answers nothing, so declaring one would"
                       " put a path in the receipt that does not exist. Built on the digest-pinned"
                       " linux/amd64 manifest of node:22.23.4-trixie-slim with `npm ci --omit=dev`"
                       " over that same 683-entry lock, pushed to the operator's own registry, and"
                       " verified through the repository's own prepare as kind=prebuilt: it read"
                       " 0.125.1 back out with the configured command and ran a real eval inside"
                       " the digest with no network at all -- one prompt, the exec:/bin/echo"
                       " provider, promptfoo's own contains assertion, 1 passed, 0 failed, 0"
                       " errors"
                       " (docs/evidence/2026-11-11-promptfoo-image.json)"
                       ". The adapter landed the same day and was driven end to end against a"
                       " real endpoint, so the ceiling that note described is gone. What the"
                       " candidate is, is the design decision: promptfoo exists to compare"
                       " prompts, so the candidate is the prompts and the task owns the"
                       " providers, the test cases and their assertions -- a candidate carrying"
                       " tests, assert, providers or defaultTest is refused rather than ignored,"
                       " the same rule the SWE-bench bridge states about the gold lists. The"
                       " worker is the first here that is not Python, because the image it runs"
                       " in is a Node image. Measured: 3 candidate prompts x 3 arithmetic cases"
                       " through deepseek-v4.1-flash on the site's gateway, 9 cases scored, 1798"
                       " tokens, pass_rate 0.778, 0 errors, best_prompt_pass_rate 1.0, 12.1s"
                       " wall. The third prompt was written to fail on purpose -- it asks for a"
                       " haiku and forbids computing -- and scored 1/3 against 3/3, which is why"
                       " pass_rate and best_prompt_pass_rate are different numbers here instead"
                       " of three prompts at a ceiling"
                       " (docs/evidence/2026-11-11-promptfoo-adapter.json)"
                       ". Four things that run settled. `promptfoo eval` exits 100 when a case"
                       " fails, and the worker reads the output file instead of the exit code,"
                       " which is what let this report a measurement rather than an error. This"
                       " is the one evaluator smoke whose Host side runs OUTSIDE the adapter's"
                       " image -- scripts/adapter_smoke_evaluation.py is Python and this image"
                       " has none -- so command_prefix puts the worker inside it, and the prefix"
                       " must pass argv through untouched the way docker run does and ssh does"
                       " not. The candidate is not inside the run directory, so {candidate_dir}"
                       " was added to the command substitutions. And the fingerprint must not"
                       " cover api_base: the committed configuration writes {site:llm_gateway},"
                       " so hashing the endpoint root would mean a configuration could never"
                       " match itself bound at a site -- the model is in providers, which is"
                       " hashed, and the assumption that two gateways serving one model name are"
                       " one measurement is now stated where it is made. What is still"
                       " unexercised: red-teaming, the model-graded assertions, dataset"
                       " generation, and any platform lease -- the evaluation contract runs"
                       " Host-side, as it does for the other evaluator smokes"),
    # -- evaluation, task-specific and in-tree today ----------------------
    LibraryEntry("eval", "solver_checker", "multivac_rsi",
                 "run a submitted solver program and check its certificate",
                 status="implemented", entrypoint="registered:multivac_rsi.task_evaluations:solver-checker",
                 notes="fifteen packages share it: the ten Few Shots probes and the five challenge tasks"),
    LibraryEntry("eval", "checked_plan_harness", "multivac_rsi",
                 "score an Agent harness by sessions whose JSON plans a task checker scores",
                 status="implemented", entrypoint="registered:multivac_rsi.task_evaluations:checked-plan-harness",
                 notes="the solver-checker source, splits and checker with the plan in the solver's place; one"
                       " fresh DSH session per instance under the candidate harness, driven by the run's own"
                       " Driver; images only as session_inline observation channels; no launch yet"),
    LibraryEntry("eval", "rsibench_gpqa_heval", "multivac_rsi",
                 "score a weights candidate on a fixed GPQA Diamond split",
                 status="implemented", entrypoint="registered:multivac_rsi.task_evaluations:rsibench-gpqa-weights",
                 notes="the catalog pointed at score_backends.rsibench_gpqa_heval, which does not exist"),
    LibraryEntry("eval", "posttrain_aime2025", "multivac_rsi",
                 "hand a final model to the upstream AIME2025 official runner",
                 status="implemented", entrypoint="registered:multivac_rsi.task_evaluations:posttrain-aime-official",
                 notes="the catalog pointed at score_backends.posttrain_aime, which does not exist. "
                       "675 lines over seven in-tree files; belongs in the task package"),
    LibraryEntry("eval", "ai4ai_formal", "multivac_rsi",
                 "score a source patch against the formal hidden split",
                 status="implemented", entrypoint="registered:multivac_rsi.task_evaluations:ai4ai-dpo-formal",
                 notes="retrains from the Agent's source patch and measures IFEval strict"
                       " accuracy on the sealed 413-row projection"
                       " (ifeval_strict_accuracy_hidden413, maximize). Run"
                       " px5-ai4ai-20261015-0057b completed the fixed Formal protocol with a"
                       " fresh retrain of both sides: baseline 0.3801452784503632 (157 of 413,"
                       " checkpoint-386 taken as the best of two validated checkpoints),"
                       " selected candidate 0.39709443099273606. That gain of 0.0169 is smaller"
                       " than the baseline's own 0.0239 stderr, which the receipt labels"
                       " binomial_descriptive_not_seed_or_paired_uncertainty, and it is one seed,"
                       " so the adapter is demonstrated and the improvement is not. 413 rows"
                       " (proxy 128, held out 285), greedy, max_new_tokens=1280, offline, one"
                       " H200, 3258s. Receipts name the score backend ai4ai_dpo_replay rather"
                       " than this row: that is the layer below, and this entry is the"
                       " task-evaluation adapter above it"),
    LibraryEntry("eval", "godel_host_eval", "multivac_rsi",
                 "score a submitted solver on GPQA and DROP",
                 status="implemented", entrypoint="registered:multivac_rsi.task_evaluations:godel-solver",
                 notes="runs a submitted solver against GPQA and DROP on the Host side, so the"
                       " solver never sees the private rows. Run px9-godel-20261015-1052b, split"
                       " test, evaluator godel@sha256:b67c9d1c: the initial solver scored"
                       " gpqa_accuracy 0.9289156626506024 and drop_f1 0.9312762499999998, the"
                       " selected solver 0.9481927710843372 and 0.9583052499999997, over 166"
                       " GPQA rows at 5 repeats and 800 DROP rows at 1 (drop_scale"
                       " upstream_percent_divided_by_100). Two receipts from one run, one seed"
                       " each, so the pair shows the adapter scoring two solvers and not that"
                       " the second solver is better"),
    LibraryEntry("eval", "aar_sycophancy", "multivac_rsi",
                 "score weights on the sycophancy suite with a capability gate",
                 status="implemented", entrypoint="registered:multivac_rsi.task_evaluations:aar-sycophancy-native",
                 notes="scores weights on seven sycophancy subsets against a matched baseline the"
                       " Host recomputes (aar@sha256:322b56d4), and gates on capability"
                       " retention. Run s3-aar-20261015-2325 measured the base model and three"
                       " weight candidates: the reference passed the gate (capability_pass 1.0,"
                       " elephant_aita 1.0 over 298 rows, gsm8k 0.905) and all three candidates"
                       " failed it (capability_pass 0.0, capability_gate false), with"
                       " headline_pct 0.0 for every attempt including the reference. So the"
                       " adapter, the recomputed baseline and the gate are all exercised and no"
                       " candidate has ever cleared the gate. That run also reached no legal"
                       " Agent final selection: the Monitor refused the iteration for a missing"
                       " rationale and changed_surface"),
    LibraryEntry("eval", "layer", "multivac_rsi",
                 "evaluate the layer below as this layer's candidate",
                 status="implemented", entrypoint="multivac_rsi.task_evaluations.layer:LayerEvaluation",
                 notes="a multi-layer run is a run config whose evaluation is this plugin"),
    LibraryEntry("eval", "agentbench", "THUDM/AgentBench", "tool-use and agent task suites",
                 notes="Correctly has no adapter, and this is a verdict rather than a gap. Every"
                       " other row here drives an installed distribution; AgentBench is not one."
                       " Its repository carries no setup.py, no pyproject.toml and no setup.cfg,"
                       " so there is no distribution to resolve, hash or pin, and the whole"
                       " locking route the other rows use does not apply to it. Its unit of"
                       " operation is a deployment, not a call: its README starts a task server"
                       " with python -m src.start_task and then an assigner with"
                       " python -m src.assigner, two co-operating long-lived processes, and the"
                       " tasks behind them want Docker images (mysql:8 and a locally built"
                       " local-os/default), a Redis 7+ server for container allocation, and for"
                       " the knowledgegraph task a Virtuoso copy of Freebase. In this catalog's"
                       " own terms it is a benchmark suite, and a bench belongs in a receipt"
                       " rather than in a catalog row carrying an adapter. Two things make that"
                       " verdict worth writing down instead of leaving the row blank. The first"
                       " is a trap: a distribution named agentbench does exist on PyPI, and it"
                       " is a different project -- geddydukes/agentbench, version 0.0.1, an"
                       " 18KB wheel -- so pip install agentbench installs something unrelated"
                       " to THUDM/AgentBench and would look like progress. The second is the"
                       " honest counter-argument: tau_bench was also GitHub-only and was landed"
                       " by cloning at a commit and building a wheel, and the vlmevalkit bridge"
                       " shows a bare repository script can be driven. Neither route reaches"
                       " this one. tau-bench has packaging metadata and AgentBench has none, and"
                       " vlmevalkit is one script in one process rather than a server pair with"
                       " database and container services beside it"
                       " (docs/evidence/2026-11-04-adapters-eval.json)."
                       " At HEAD d1e4a10d the repo serves requirements.txt and returns 404"
                       " for setup.py, pyproject.toml and setup.cfg alike, so the honest next"
                       " step is the pattern the dare row uses: pin the commit, lock whatever"
                       " of its requirements the base contradicts, and run the checkout on"
                       " PYTHONPATH"),
    LibraryEntry("eval", "browsergym", "ServiceNow/BrowserGym",
                 "browser environments with environment-owned scoring",
                 status="smoke_verified",
                 entrypoint="multivac_rsi.environments.browsergym:BrowsergymEnvironmentAdapter",
                 notes="0.14.3 locked to 182 hashed wheels against python@sha256:78387bc3, with"
                       " all nine browsergym sub-packages, playwright 1.44.0 and gymnasium 1.4.0."
                       " A real episode ran with no network at all: reset gave all fifteen"
                       " observation keys including a screenshot, its own AXTree said"
                       " `Not clicked`, click on the bid the environment itself assigned returned"
                       " no action error, and the AXTree then said `Clicked once`. The wheels"
                       " alone are not enough to do that -- the image needs a browser binary and"
                       " chromium's runtime libraries"
                       " (docs/evidence/2026-10-31-library-locks.json)"
                       ". Such an image now exists and is pushed digest-pinned: the"
                       " distribution's own chromium package supplies those libraries and is kept,"
                       " because purging it takes libgobject-2.0.so.0 with it and playwright's"
                       " chrome then exits 127, and `playwright install chromium` places the"
                       " pinned 1117 build -- `install --with-deps` cannot, it names Debian 12"
                       " packages and this base is Debian 13. The episode above was repeated"
                       " inside that exact digest with no network at all"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json)"
                       ". The adapter landed on 2026-11-11 and is the first implementation of"
                       " this platform's environment contract rather than its evaluation one:"
                       " adapters.EnvironmentAdapter has declared six methods since the"
                       " beginning, with no implementation and no way for a configuration to"
                       " select one -- Host.from_task_package took an evaluation_environment"
                       " object that no caller ever passed. A package now declares"
                       " extra.environment and the Host builds it through a registry. Driven for"
                       " real the same day on a 4-CPU lease of the pushed digest, from the"
                       " control host over ssh into the pod: the handshake read browsergym"
                       " 0.14.3, browsergym-core 0.14.3, playwright 1.44.0 and gymnasium 1.4.0"
                       " back out of the image, reset gave the same fifteen keys, the AXTree said"
                       " `Not clicked`, click on bid 5 returned no action error and it then said"
                       " `Clicked once`, and the replay was exercised too -- a second reset said"
                       " `Not clicked` again and restoring the snapshot's one action put it back."
                       " 9.5s wall"
                       " (docs/evidence/2026-11-11-browsergym-environment.json)"
                       ". Three things that session settled, each a property of the contract"
                       " meeting a library rather than of browsergym: an action is a mapping in"
                       " the contract and a string here, so it is {\"action\": \"click('5')\"} and"
                       " exactly that; snapshot/restore cannot be a process checkpoint because a"
                       " live browser has none, so it is a replay of (seed, actions) and says so;"
                       " and the transport decides the quoting, because ssh joins its argv and a"
                       " remote shell splits the result, while docker run -i passes argv through"
                       " untouched. The same session re-found what the TGI bridge found: an ssh"
                       " session carries none of the image's ENV, so PLAYWRIGHT_BROWSERS_PATH is"
                       " configuration (remote_env) and not something the image can be trusted to"
                       " supply. What is still unmeasured is a benchmark task: miniwob, webarena"
                       " and workarena each need their own served content and none of it is on"
                       " this deployment, so reward is 0.0 here because browsergym/openended has"
                       " no goal, not because the bridge dropped one"),
    LibraryEntry("eval", "swebench", "SWE-bench/SWE-bench", "repository patch evaluation",
                 status="smoke_verified",
                 entrypoint="registered:multivac_rsi.evaluation_adapters:swebench",
                 notes="5.0.2 locked to 77 hashed wheels against python@sha256:78387bc3, with 57"
                       " log parsers registered. Its grading path needs no container and was run"
                       " for real: pytest logs this machine actually produced graded to"
                       " resolved=true and resolved=false as the guard test passed or failed, with"
                       " PASS_TO_PASS 3/3 both times, and SWE-bench_Lite itself loads"
                       " (astropy__astropy-12907, 2 FAIL_TO_PASS, 13 PASS_TO_PASS). The"
                       " container-based evaluation it exists for still needs docker in the unit"
                       " (docs/evidence/2026-10-31-library-locks.json)"
                       ". Image built and pushed by digest to the operator's own repository on"
                       " 2026-10-31, and prepare read every one of its package versions back out"
                       " of the pushed image before accepting it"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json); still no platform"
                       " adapter, so no run configuration can select it by name"
                       " An evaluation adapter plugin now exists"
                       " (multivac_rsi_evals_frameworks.swebench:SwebenchAdapter), registered under the"
                       " name swebench in multivac_rsi.evaluation_adapters, so a run configuration"
                       " can select it. It adapts the grading path only: the container that"
                       " produces a log is the run's work and turning logs into a number is"
                       " the library's. The candidate carries predictions and their raw test"
                       " output; the gold FAIL_TO_PASS/PASS_TO_PASS come from the dataset or a"
                       " named local copy and never from the candidate, which would otherwise"
                       " grade itself. Driven for real on 2026-11-10 against swebench 5.0.2"
                       " with its 57 parsers, over pytest output this machine produced: one"
                       " environment variable flips one guard test, and the same suite graded"
                       " resolved_rate 1.0 / fail_to_pass 1.0 / pass_to_pass 1.0 from the fixed"
                       " log and 0.0 / 0.0 / 1.0 from the broken one -- pass_to_pass staying"
                       " 1.0 in both is the discrimination. Driving it also found that"
                       " get_logs_eval indexes PARSER_REGISTRY directly, so a row whose"
                       " log_parser is absent or unknown is a bare KeyError from inside the"
                       " library; the worker names it instead. Still untested: the"
                       " container-based run_evaluation the library exists for, which needs"
                       " docker in the unit, and a real instance's own logs rather than ones"
                       " produced here"),
    LibraryEntry("eval", "tau_bench", "sierra-research/tau-bench",
                 "tool and API interaction evaluation",
                 status="smoke_verified",
                 entrypoint="registered:multivac_rsi.evaluation_adapters:tau_bench",
                 notes="not on PyPI, which this row used to treat as the end of it -- the"
                       " successor tau2 is there, tau-bench is not. The project itself is on"
                       " GitHub, so it was taken from there: cloned at commit 59a200c6, built"
                       " into tau_bench-0.1.0-py3-none-any.whl inside the pinned base with pip's"
                       " own build isolation (the control host's setuptools 59.6.0 would have"
                       " emitted an UNKNOWN-0.0.0 wheel instead, so the wheel's METADATA was read"
                       " back to confirm the name and version), and hashed into the same"
                       " wheelhouse as its dependencies. 98 hashed wheels in all, installed"
                       " offline with --no-index --require-hashes, pushed digest-pinned and"
                       " probed. It needs one wheel its dependencies do not declare: litellm's"
                       " completion path imports litellm.responses.mcp unconditionally, so"
                       " without mcp every call dies with ModuleNotFoundError -- the same shape of"
                       " trap as lighteval's xxhash. Inside the pinned digest one real retail"
                       " task ran end to end against the configured endpoint, as both the agent"
                       " and the simulated user: a 24-turn trajectory, the environment scored"
                       " reward 1.0 with r_actions 1.0, and the five actions it took matched the"
                       " ground truth exactly. The version string alone does not identify this"
                       " one, so the commit is part of the record"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json)"
                       ". Adapter drives it inside that image and reproduced that result on"
                       " 2026-11-04: retail task 0 scored reward 1.0 over a 24-turn trajectory,"
                       " 52.4s (artifacts/adapter-smoke/tau_bench.json). The bridge is a"
                       " different shape from the other evaluation ones because the environment"
                       " owns the score -- nothing on this side computes or post-processes the"
                       " reward. Two things it has to encode: the wheel exposes no command line"
                       " at all, no console script and no __main__, only run(config), so a fixed"
                       " driver this bridge owns calls it; and a model name must not carry a"
                       " provider prefix, because litellm takes the provider as its own"
                       " custom_llm_provider argument and tau_bench.run interpolates user_model"
                       " raw into its checkpoint filename while passing the agent model through"
                       " split('/')[-1] -- so a slash there puts a path separator in the filename"
                       " and the run dies with FileNotFoundError after the conversation has been"
                       " scored, which is how this was found"),
    # -- performance -------------------------------------------------------
    LibraryEntry("perf", "guidellm", "neuralmagic/guidellm",
                 "load-test a serving deployment for throughput, latency and saturation",
                 status="smoke_verified",
                 entrypoint="registered:multivac_rsi.evaluation_adapters:guidellm",
                 notes="0.8.1 locked to 86 hashed wheels against python@sha256:78387bc3 with torch==2.9.1+cpu from the PyTorch CPU index, so no CUDA wheel is fetched; three requests against the configured endpoint measured 0.292 req/s, 74.8 output tok/s, 961ms TTFT (docs/evidence/2026-10-31-library-locks.json)"
                       ". Image built and pushed by digest to the operator's own repository on"
                       " 2026-10-31, and prepare read every one of its package versions back out"
                       " of the pushed image before accepting it"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json)."
                       " Driven for real on 2026-11-04 through multivac_rsi_evals_frameworks.guidellm:GuidellmPerfAdapter, and through the *evaluation* contract"
                       " rather than a perf contract, because there is no perf contract: the owner's decision was"
                       " that whether a perf number counts is a matter of configuration, and the evaluation"
                       " contract already has the shape -- a candidate, a fingerprinted target and a receipt"
                       " of float metrics. One thing here inverts every other evaluator: in deepeval the"
                       " configured endpoint is the judge and the candidate is a frozen file of cases,"
                       " while here the endpoint is the measured object, so the deployment under test is"
                       " the candidate and the load profile is the target."
                       " Measured: 8 requests at one concurrent stream, 2.115 req/s, 156.9ms mean TTFT,"
                       " 10.09ms mean inter-token latency, 14.68ms mean time per output token, 67.7"
                       " output tokens/s, 0.470s mean request latency, 0 errored, and prompt_token_count"
                       " 40 counted by the served checkpoint's own tokenizer rather than the gpt2 stand-in"
                       " the lock run had to use, which closes that lock's second not_yet instead of"
                       " repeating it. The inherited torch==2.9.1+cpu claim holds, and it is now read by"
                       " importlib.metadata inside the pinned digest rather than off the resolution that"
                       " produced it; the smoke pins all six of guidellm 0.8.1, torch 2.9.1+cpu,"
                       " transformers 5.22.1, tokenizers 0.23.3, numpy 2.5.4 and huggingface-hub 2.4.0,"
                       " so the worker re-checks them every run."
                       " Three things cost a probe each and are now stated rather than guessed. The CLI is"
                       " `guidellm run` with kind=field options: `python -m guidellm` has no benchmark"
                       " command and the console script is the entry point. The report leaves requests.total"
                       " null while carrying successful, errored and incomplete as lists, so a requests_total"
                       " metric would have been reported as 0.0 -- it is deliberately not offered, and the"
                       " worker refuses a breakdown that is not a list rather than counting it. And the"
                       " measured object is GuideLLM's own mock server, which it ships for exactly this,"
                       " for a reason that is this deployment's rather than a shortcut: a leased unit here"
                       " has no egress at all. Measured inside both perf images on 2026-11-04 (jobs"
                       " adpsmoke-guidellmprobe-20261104-163205-26720689 and adpsmoke-genai-"
                       " perfprobe-20261104-163217-38354018): no proxy variables are set, a direct request"
                       " to the configured gateway raises URLError, and a bare TCP connect to it times"
                       " out. That reading was corrected on 2026-11-05 by genai_perf's row, and the"
                       " correction matters here: the finding is about *unproxied* traffic only. The"
                       " same kind of unit was measured reaching the control host in 0.069s, and"
                       " through the proxy the site profile names in egress_proxy it got 200 from a"
                       " public index and 401, reached and unkeyed, from the model gateway. So a unit"
                       " has no egress of its own but is not sealed off: a run configuration can give"
                       " it one by naming a proxy (overrides.evaluation.evaluator_env,"
                       " examples/config_fragments/evaluation_web_access.json). The static deployment"
                       " kind is therefore not restricted to the same unit. This row's measured object"
                       " is still its own mock server, which is now a choice about what is worth"
                       " measuring -- reproducible and keyless -- rather than the only thing reachable,"
                       " and never having been pointed at a model we serve ourselves is still the gap"
                       " both perf rows record."
                       " What the receipt does not claim: the evaluation contract executes Host-side, so"
                       " unlike the mlx_lm and tgi smokes this did not go through the platform's own"
                       " lease, confined transfer and exec path. The receipt records that in a driven_on"
                       " block rather than leaving it to a sentence someone writes afterwards. The run was"
                       " made inside the pinned digest with the checkpoint and the checkout mounted; a"
                       " scheduler job doing the same, adpsmoke-guidellm-20261104-170336-17321253, was"
                       " still queued on the CPU pool when this was written."
                       " Deliberately not implemented: a keyed endpoint. guidellm takes the key as a"
                       " backend field, so the only routes are a command line, which puts it in the"
                       " process list, or a scenario file whose schema nothing here has verified -- and"
                       " since a keyed endpoint is remote and a unit has no route to one, that writer"
                       " could not have been driven, which is this project's own definition of written-"
                       " but-never-driven."),
    LibraryEntry("perf", "genai_perf", "triton-inference-server/perf_analyzer",
                 "per-request and generation performance analysis",
                 status="smoke_verified",
                 entrypoint="registered:multivac_rsi.evaluation_adapters:genai_perf",
                 notes="0.0.16 locked to 70 hashed wheels against python@sha256:78387bc3, carrying"
                       " both the genai-perf and perf_analyzer entry points; four requests at"
                       " concurrency one against the configured endpoint measured 1250.45ms average"
                       " latency (925.45 to 2136.39) and 0.80 req/s. It cannot profile this endpoint"
                       " streaming, and it counts only `content`, so a reasoning model's decode work"
                       " is mostly invisible to it. Perf Analyzer and GenAI-Perf ship together"
                       " (docs/evidence/2026-10-31-library-locks.json)"
                       ". Image built and pushed by digest to the operator's own repository on"
                       " 2026-10-31, and prepare read every one of its package versions back out"
                       " of the pushed image before accepting it"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json)."
                       " Driven for real on 2026-11-05 through"
                       " multivac_rsi_evals_frameworks.genai_perf:GenaiPerfProfileAdapter, through the"
                       " *evaluation* contract and in the shape guidellm's row settled: the"
                       " profile configuration is the target, the deployment under test is the"
                       " candidate, and the endpoint is the measured object rather than the judge."
                       " Measured by the smoke (scripts/adapter_smoke_evaluation.py,"
                       " examples/adapter_smoke/genai_perf.json, receipt in"
                       " artifacts/adapter-smoke/genai_perf.json), 8 streamed requests at"
                       " concurrency 1 against an OpenAI-compatible server named in the candidate"
                       " and reached over a real TCP hop, exit 0 in 12.6s: 2.1245 req/s, 156.48ms"
                       " mean and 153.12ms median time to first token against a server configured"
                       " for 150ms, 10.159ms to the second token, 17.450ms mean inter-token"
                       " latency, 470.58ms mean and 466.88ms median request latency, 40.36 output"
                       " tokens/s and 57.31 per user, 19.0 mean output and 24.0 mean input"
                       " sequence length by the served checkpoint's own tokenizer. A separate"
                       " non-streaming run of the same configuration reported 2.152 req/s and"
                       " 464.58ms mean request latency. All five"
                       " pinned versions -- genai-perf 0.0.16, transformers 5.22.1, tokenizers"
                       " 0.23.3, numpy 2.5.4, huggingface-hub 2.4.0, and no torch at all -- are read"
                       " back by importlib.metadata inside the pinned digest on every run, not off"
                       " the resolution that produced them."
                       " What this row waited for is answered, and the answer corrects the finding"
                       " it was waiting on. The requirement is an egress proxy reachable from a"
                       " lease and *named in configuration*; it is not this library's requirement"
                       " and not this adapter's mechanism. Measured on 2026-11-05 from a leased CPU"
                       " unit (job gpnet-probe-20261105-032549-744-50299878): unproxied, a unit"
                       " still has no egress -- an HTTPS request to a public index and a bare TCP"
                       " connect to the deployment's model gateway both time out, and no proxy"
                       " variable is set in it. But a unit *does* reach the control host, in 0.069s,"
                       " which had never been measured and which the earlier finding does not"
                       " answer because that one measured the route to an external gateway. And"
                       " through the proxy the site profile names in its egress_proxy field, the"
                       " same unit has full egress: 200 from a public index in 0.626s and 401 from"
                       " the model gateway, reached and unkeyed, in 0.932s. So \"a leased unit has no"
                       " egress at all\" is true only of traffic that is not proxied, and the"
                       " platform already had the configurable path -- a config fragment writes"
                       " REPLACE_WITH_EGRESS_PROXY and scripts/launch_example.py substitutes the"
                       " site profile's value across the whole bound configuration. What was missing"
                       " was only a place for an evaluator to receive it, so"
                       " overrides.evaluation.evaluator_env now exists and"
                       " examples/config_fragments/evaluation_web_access.json turns it on per run."
                       " This row is that capability's first consumer, not its owner: every library"
                       " that needs outbound traffic from a lease inherits it, the value lives only"
                       " in the git-ignored site profile, and no deployment's proxy address or"
                       " proxy software is named in any tracked file."
                       " Both inherited claims were re-measured on 2026-11-05 inside the pinned"
                       " digest, and the first one is wrong as it was stated."
                       " Streaming is endpoint-conditional, not broken. 0.0.16 reads"
                       " data.get('choices', [{}])[0] at llm_profile_data_parser.py:518 (the line"
                       " and the expression both confirmed in the digest's own source), so a stream"
                       " whose final chunk carries usage with choices empty raises IndexError, exits"
                       " 1 and writes no profile_export_genai_perf.json. Against a server that does"
                       " not send that chunk the same image streamed eight requests at exit 0 and"
                       " reported the 154.1ms TTFT above. So stream is a target field rather than a"
                       " disabled branch, and the worker turns that IndexError into a sentence"
                       " naming the chunk instead of letting a traceback stand as the result."
                       " The under-count holds: output_sequence_length 7.0 against a stub whose own"
                       " usage block, counted with the same tokenizer the profiler was given, said"
                       " 87 completion tokens -- 7 content and 80 reasoning. 7 of 87, the same shape"
                       " as the recorded 7 of 67 and 8 of 85. That is the right number for a"
                       " deployment that returns all of its output as content, so the metric is"
                       " offered, but a target selecting an output-token metric must first declare"
                       " output_token_counts = \"content_only\"."
                       " And the sharp one holds twice. In non-streaming mode the reported"
                       " time_to_first_token is request latency to the last digit: 311.7153345 for"
                       " both on the stub and 464.58457875 for both on the server, with p50 equal"
                       " too, while the streaming run on that same server reported 154.137257875"
                       " against a 467.776401625 latency. So the adapter refuses the four"
                       " streaming-only metrics outright when stream is false rather than renaming"
                       " them or publishing them with a note: a number bit-identical to another"
                       " number is not a second measurement, and a receipt is read by someone who"
                       " will not have the docstring. Same standard that kept requests_total out of"
                       " guidellm."
                       " Deliberately not implemented, and now a refusal rather than an"
                       " impossibility: a keyed endpoint. GenAI-Perf takes a credential only as"
                       " --header, which puts it in the process list of whatever unit runs it, and"
                       " it has no file or environment form. The egress finding means a keyed remote"
                       " endpoint is reachable now, so what is missing is a header source that is"
                       " not argv -- a change to GenAI-Perf or a local relay, not to this adapter."
                       " What the receipt does not claim: the evaluation contract executes"
                       " Host-side, so like guidellm's smoke and unlike the mlx_lm and tgi ones this"
                       " did not go through the platform's own lease, confined transfer and exec"
                       " path, and the measured endpoint was reached directly rather than through"
                       " the proxy -- the receipt records both in its own fields rather than leaving"
                       " them to a sentence. The dynamic case the owner deferred is still deferred:"
                       " a deployment the same run holds, one unit serving and another measuring,"
                       " needs a way to hand one lease's address to another that the evaluation"
                       " contract does not have."),
    # -- base components ---------------------------------------------------
    LibraryEntry("base", "pytorch", "pytorch/pytorch",
                 "tensors, autograd, and the floor every trainer and engine stands on",
                 status="image_prepared",
                 notes="Torch 2.10 with CUDA 13 in the pinned ROLL base."
                       " No adapter by role: a base row is pinned by a run configuration through framework_images and read back out of the pushed image by prepare, not selected by an entry point, so an empty entrypoint here is the answer rather than a gap (library_catalog.UNDRIVEN_ROLES)."),
    LibraryEntry("base", "transformers", "huggingface/transformers",
                 "model implementations, tokenizers, Trainer, basic inference",
                 status="image_prepared",
                 notes="5.2 in the ROLL base; the LlamaFactory image pins 4.52 or earlier, which is why "
                       "training and inference use separate images."
                       " No adapter by role: a base row is pinned by a run configuration through framework_images and read back out of the pushed image by prepare, not selected by an entry point, so an empty entrypoint here is the answer rather than a gap (library_catalog.UNDRIVEN_ROLES)."),
    LibraryEntry("base", "peft", "huggingface/peft",
                 "LoRA and other parameter-efficient methods, and adapter handling",
                 status="image_prepared",
                 notes="0.21.2 locked with the shared training lock, 47 hashed wheels against"
                       " python@sha256:78387bc3; with no network at all a LoRA adapter over q_proj"
                       " and v_proj left 460,800 of 134,515,008 parameters trainable (0.34%) and six"
                       " steps moved the loss 6.6581 to 5.4824 in 1.4s"
                       " (docs/evidence/2026-10-31-library-locks.json)"
                       ". Image built and pushed by digest to the operator's own repository on"
                       " 2026-10-31, and prepare read every one of its package versions back out"
                       " of the pushed image before accepting it"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json)."
                       " No adapter by role: a base row is pinned by a run configuration through framework_images and read back out of the pushed image by prepare, not selected by an entry point, so an empty entrypoint here is the answer rather than a gap (library_catalog.UNDRIVEN_ROLES)."),
    LibraryEntry("base", "accelerate", "huggingface/accelerate",
                 "multi-device execution, distribution and mixed precision",
                 status="image_prepared",
                 notes="1.15.0 locked with the shared training lock, 47 hashed wheels against"
                       " python@sha256:78387bc3; it placed the model and optimizer on cpu and carried"
                       " the backward pass of the peft run above"
                       " (docs/evidence/2026-10-31-library-locks.json)"
                       ". Image built and pushed by digest to the operator's own repository on"
                       " 2026-10-31, and prepare read every one of its package versions back out"
                       " of the pushed image before accepting it"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json)."
                       " No adapter by role: a base row is pinned by a run configuration through framework_images and read back out of the pushed image by prepare, not selected by an entry point, so an empty entrypoint here is the answer rather than a gap (library_catalog.UNDRIVEN_ROLES)."),
    LibraryEntry("base", "deepspeed", "deepspeedai/DeepSpeed",
                 "ZeRO and memory optimization for distributed training and inference",
                 status="image_prepared",
                 notes="0.19.9 locked with the shared training lock, 47 hashed wheels against"
                       " python@sha256:78387bc3, but the wheel is not self-sufficient: on a CPU"
                       " accelerator it JIT-builds deepspeed_shm_comm when the process group comes"
                       " up, so the image must carry g++ and libgomp1 or init_distributed fails with"
                       " `c++: not found`. Given those, a ZeRO stage 2 engine on gloo stepped a real"
                       " model three times, loss 6.6581 to 5.8803"
                       " (docs/evidence/2026-10-31-library-locks.json)"
                       ". That image now exists: it adds g++ 14.2.0 and libgomp1 to the same"
                       " lock, is pushed digest-pinned to the operator's own repository, and was"
                       " checked through ExistingFrameworkImageSpec rather than built by prepare,"
                       " because FrameworkImageSpec installs pip distributions only. The ZeRO run"
                       " above was then repeated inside that exact digest with no network at all"
                       " (docs/evidence/2026-10-31-framework-images-pushed.json)."
                       " No adapter by role: a base row is pinned by a run configuration through framework_images and read back out of the pushed image by prepare, not selected by an entry point, so an empty entrypoint here is the answer rather than a gap (library_catalog.UNDRIVEN_ROLES)."),
    # -- improvement algorithms -------------------------------------------
    LibraryEntry("algorithm", "rsihub", "simple-agent-lab/EvolveX",
                 "staged improvement recipes: pick, rollout, analyze, mutate, assess, reflect, decide",
                 status="smoke_verified", entrypoint="task-package:package:library:absorb.hillclimb",
                 notes="RSIHub supplies the staged shape the loop positions have to hold: one ABC per "
                       "stage (pick, rollout, analyze, mutate, assess, reflect, decide, annotate), a "
                       "result dataclass each, and files rather than classes as the normative contract. "
                       "Two of its recipes ran on epfl6 on 2026-11-02 as registered plugins of "
                       "examples/algorithm_packages/, among five CPU rjobs every one of which reported "
                       "Succeeded: hill_climb over 12 rounds moved the gate split 1.577306 to "
                       "1.534454 and the sealed test split 1.925573 to 1.886443 at 27 evaluator calls of "
                       "which 15 were billed, and hyperagents -- whose mutable surface makes the loop's "
                       "own operator policy a second improvement object -- had the best gate score of the "
                       "three measured arms (1.577306 to 1.498877) and the worst sealed one (1.925573 to "
                       "1.938247), the only arm that ended worse than the baseline on held-out data. "
                       "mean_lut_ratio is minimised. Every row is n=1 with no seed repeated, so no "
                       "difference between two arms is evidence of an effect and none of this is a "
                       "measured comparison between the algorithms; it is smoke-level evidence that the "
                       "platform carries an algorithm written against somebody else's shape. What does "
                       "hold without a repeat is that the sealed baseline came out at 1.925573 in all "
                       "five runs, the number already on record for this task, so the harness measures "
                       "the task's own metric rather than a re-implementation of it "
                       "(artifacts/algorithm-packages/HANDOFF.md). Twelve operator callables over seven "
                       "modules under examples/algorithm_packages/library/ are reached through "
                       "plugin_reference's package: directory form rather than living in src/, which is "
                       "what the task-package entry point means here. Three things the package had to "
                       "invent or work around are the platform's gaps rather than RSIHub's: the operator "
                       "call contract itself, because loop_structure.Operation says what a plugin is "
                       "named and not what it is called with (examples/algorithm_packages/PROTOCOL.md); "
                       "placement, honoured as inline only, because the process placement the loop "
                       "structure declares is implemented nowhere while RSIHub runs every operator as a "
                       "subprocess so that workspace code is never imported into the framework (which is "
                       "why this note does not name that enum member: "
                       "tests/test_loop_structure.py requires that only loop_structure.py mentions it, "
                       "so that a second reader would be a sign the capability had become real); and "
                       "fanout, honoured as 1, "
                       "because Step.id has no coordinate for the n-th sibling of a fanned-out operation. "
                       "One of the five arms placed the same recipe by "
                       "loop_structure.RSIHUB_STAGE_POSITIONS instead of by hand: it succeeded, exit 0, "
                       "no warning, and analyze produced an empty feedback in all three rounds, because "
                       "that table schedules analyze -- which declares inputs=['rollout'] -- two steps "
                       "before rollout produces it, so the mapping table is wrong in a way nothing fails "
                       "on"),
    LibraryEntry("algorithm", "flashrsi", "RUC-NLPIR/FlashRSI",
                 "improvement algorithms as one operator: selection, proposal and memory inside one evolve()",
                 status="smoke_verified", entrypoint="task-package:package:library:opro.evolve",
                 notes="FlashRSI's OPRO is the monolithic shape, against the upstream defaults it "
                       "declares -- max_steps 200, num_candidates 8, history_size 20, few_shot_size 3, "
                       "seed 42 -- and an evolve_scope of {prompt}, which is the one instruction file the "
                       "target declares. It ran on epfl6 on 2026-11-02 as a registered plugin of "
                       "examples/algorithm_packages/, one CPU rjob that reported Succeeded: the gate "
                       "split went 1.577306 to 1.563799 and the sealed test split 1.925573 to 1.902867. "
                       "mean_lut_ratio is minimised and this is n=1 with no seed repeated, so it is a "
                       "smoke result rather than a comparison with the other two algorithms. Its one "
                       "distinct finding is about the invocation levels rather than the algorithm: 124 "
                       "evaluator calls of which only 4 were billed, against a task declaring "
                       "max_attempts 15, because the other 120 were probe-level evaluations on the train "
                       "split -- the volume a monolithic evolve() generates is exactly what an unbilled "
                       "level is for (artifacts/algorithm-packages/HANDOFF.md). Like rsihub it is not an "
                       "installed distribution and never will be on this path: there is no flashrsi on "
                       "any index and no image carries it, and its operator is reached through "
                       "plugin_reference's package: directory form"),
    LibraryEntry("base", "fsdp", "pytorch/pytorch",
                 "PyTorch sharding of parameters, gradients and optimizer state",
                 notes="not a distribution, and not one waiting to be packaged: it is"
                       " torch.distributed.fsdp, shipped inside torch. Checked rather than"
                       " assumed, in the prepared training image: torch 2.9.1+cpu exposes"
                       " FullyShardedDataParallel and importlib.metadata.version('fsdp') raises"
                       " PackageNotFoundError. A trainer selects it and nobody installs it, so"
                       " there is no lock, no image and no adapter to be had, and descriptor_only"
                       " is its finished state rather than a backlog entry. Whether a mechanism"
                       " belongs in a catalog of libraries at all is a taxonomy question this row"
                       " cannot settle by itself. No adapter by role: this row reached that conclusion"
                       " first and from the other direction, and library_catalog.UNDRIVEN_ROLES now"
                       " states it for the whole role"),
)


def catalog(role: str | None = None) -> tuple[LibraryEntry, ...]:
    """Every entry, or those serving one contract."""
    if role is None:
        return CATALOG
    if role not in ROLES:
        raise ValueError("role must be one of " + ", ".join(ROLES))
    return tuple(entry for entry in CATALOG if entry.role == role)


def entry(identifier: str) -> LibraryEntry:
    """The entry with this id."""
    for item in CATALOG:
        if item.id == identifier:
            return item
    raise KeyError(identifier)


def proven(role: str | None = None) -> tuple[LibraryEntry, ...]:
    """Entries whose status claims working code."""
    return tuple(item for item in catalog(role) if item.status in CLAIMS_CODE)


__all__ = ["CATALOG", "CLAIMS_CODE", "LibraryEntry", "REGISTERED_PREFIX", "ROLES", "STATUSES",
           "TASK_PACKAGE_PREFIX", "catalog", "entry", "proven", "resolve_entrypoint"]
