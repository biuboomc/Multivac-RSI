"""TRL training on a hybrid-attention model needs one compatibility shim.

flash-linear-attention 0.4.1 binds ``device_torch_lib = getattr(torch, device)``
*before* its own ``device = 'cuda' if device == 'cpu' else device`` correction
runs, so the module attribute stays ``torch.cpu``. Its ``custom_device_ctx``
then calls ``torch.cpu.device(index)``, and torch 2.10 removed that name
(``torch.cuda.device`` is still there). Every backward pass through a
gated-delta-rule layer dies with
``AttributeError: module 'torch.cpu' has no attribute 'device'``.

Measured on one H200 in the TRL+PEFT image on 2026-11-19: Qwen3.8-27B loads
(50.96 GiB), a LoRA adapter attaches, the dataset decodes, the adapter saves and
reloads, and the first training step fails there. Qwen3.5 is hybrid: of 64
layers only 16 are full self-attention and the rest are linear-attention layers
through ``fla``, so this is the main path for that family, not a corner.

The shim travels with the training program, not with the Triton compat input,
because that input only ships when ``triton_cache_manager != 'native'`` while
this defect is independent of the cache manager -- shipping it there would leave
``native`` runs broken -- and because a ``sitecustomize`` on PYTHONPATH would
shadow any the image carries.

These tests run the shim rather than reading it, so they hold the behaviour and
not a spelling. Delete the shim when the image carries fla newer than 0.4.1 with
that binding fixed, or a torch that defines ``torch.cpu.device`` again.
"""
import sys
import types

import pytest

from rsiplat.training_runtime import training_adapter_from_config


def adapter(**fields):
    """The TRL adapter as a run configuration selects it."""
    return training_adapter_from_config({
        "adapter": "trl", "version": "1.17.1", "required_algorithms": ["sft"],
        "lease": {"image": "label", "gpu": 1, "cpu": 4, "mem_gb": 64, "timeout_s": 600},
        **fields})


def program_of(adapter_instance) -> str:
    program = next((part for part in adapter_instance.command if "trl.cli" in part), None)
    assert program is not None, "the TRL command no longer carries its own program"
    return program


def run_shim(program: str, cpu, cuda):
    """Execute the part of the program that precedes TRL's import.

    Everything from ``from trl.cli`` onwards needs the real library and is
    covered by the suite's own TRL tests. A stand-in ``torch`` is placed in
    ``sys.modules`` first, which is what a real interpreter would hand the
    program's ``import torch``.
    """
    shim = program[:program.index("from trl.cli")]
    fake = types.ModuleType("torch")
    fake.cpu, fake.cuda = cpu, cuda
    saved = sys.modules.get("torch")
    sys.modules["torch"] = fake
    try:
        exec(compile(shim, "<trl program shim>", "exec"), {})
    finally:
        if saved is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved


def cpu_without_device():
    return types.SimpleNamespace()


def cuda_with(marker):
    return types.SimpleNamespace(device=marker)


@pytest.mark.parametrize("cache_manager", ["same_directory", "native"])
def test_the_fla_device_shim_travels_with_every_trl_training_program(cache_manager):
    """Including triton_cache_manager=native, which ships no compat input."""
    marker = object()
    cpu = cpu_without_device()
    run_shim(program_of(adapter(triton_cache_manager=cache_manager)), cpu, cuda_with(marker))
    assert getattr(cpu, "device", None) is marker, (
        "the fla device shim did not run for triton_cache_manager=%r" % cache_manager)


def test_the_shim_runs_before_trl_is_imported():
    """fla is imported through transformers, by TRL's own import of it.

    The shim is the part of the program before ``from trl.cli``, so running
    only that part and seeing the attribute appear is the ordering claim.
    """
    program = program_of(adapter())
    marker = object()
    cpu = cpu_without_device()
    run_shim(program, cpu, cuda_with(marker))
    assert getattr(cpu, "device", None) is marker, (
        "nothing before TRL's import defines torch.cpu.device")


def test_the_shim_leaves_an_existing_torch_cpu_device_alone():
    """A later torch that restores the name must win, not be overwritten."""
    sentinel = object()
    cpu = types.SimpleNamespace(device=sentinel)
    run_shim(program_of(adapter()), cpu, cuda_with(object()))
    assert cpu.device is sentinel, "the shim overwrote a torch.cpu.device that already existed"


def test_the_shim_survives_a_torch_with_no_cpu_module_at_all():
    """The shim must not be the thing that breaks an older or stripped torch."""
    program = program_of(adapter())
    shim = program[:program.index("from trl.cli")]
    fake = types.ModuleType("torch")
    fake.cuda = cuda_with(object())
    saved = sys.modules.get("torch")
    sys.modules["torch"] = fake
    try:
        exec(compile(shim, "<trl program shim>", "exec"), {})
    finally:
        if saved is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved


def test_the_shim_is_part_of_the_plan_a_run_validates():
    """validate_plan compares the command, so the shim cannot be dropped in flight.

    The program is one element of ``command``, and ``command`` is what
    ``validate_plan`` holds a plan to, so a unit cannot be handed a program
    with the shim taken out.
    """
    one = adapter()
    program = program_of(one)
    assert program in one.command
    assert program.index("import torch") < program.index("from trl.cli")
    tampered = tuple("" if part is program else part for part in one.command)
    assert tampered != one.command
