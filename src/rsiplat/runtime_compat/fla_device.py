"""Applied in every interpreter a TRL training runs in, the launcher's children included.

``trl sft`` does not train in the process that calls it. Measured by reading
TRL 1.17.1's own source in the training image (2026-11-19):
``trl.cli.main`` dispatches to ``TrainingCommand.run``, which calls
``cli.accelerate_launcher.launch_training_script`` -> ``accelerate``'s
``launch_command`` -> ``simple_launcher``, and that is
``subprocess.Popen(cmd, env=current_env)``. The training script is a **separate
interpreter**, so a compatibility shim applied by the program that calls
``trl.cli.main`` never reaches the process that runs the backward pass.

``sitecustomize`` is imported by ``site`` at the start of every interpreter, and
``PYTHONPATH`` reaches the child because ``simple_launcher`` copies the
environment. So this module is where a shim has to live to be there when fla
runs.

Two things it is careful about.

* **It does not import torch unless the process is going to use it.** This
  module runs in *every* interpreter started inside the unit, including the
  training bootstrap's one-line dependency-version probe, and importing torch
  costs about nine seconds. The TRL program sets ``RSI_TRL_FLA_SHIM`` before it
  hands over, and ``accelerate`` passes the environment on, so the shim applies
  in the program and its training children and nowhere else.

* **It does not take ``sitecustomize`` away from the image.** The TRL+PEFT
  image carries its own (``/usr/lib/python3.12/sitecustomize.py``, observed in
  the same probe), and a module of this name on ``PYTHONPATH`` shadows it. So
  the one it shadowed is found and executed first, whatever this process is
  for.

The shim itself: flash-linear-attention 0.4.1 binds
``device_torch_lib = getattr(torch, device)`` before its own
``device = 'cuda' if device == 'cpu' else device`` correction runs, so that
attribute stays ``torch.cpu``; its ``custom_device_ctx`` then calls
``torch.cpu.device(index)``, and torch 2.10 removed that name while
``torch.cuda.device`` remains. Every backward pass through a gated-delta-rule
layer dies with ``AttributeError: module 'torch.cpu' has no attribute
'device'``. The Qwen3.5 family is hybrid -- 48 of its 64 layers are
linear-attention layers through fla -- so this is its main path, not a corner.

Delete this once the image carries fla newer than 0.4.1 with that binding
fixed, or a torch that defines ``torch.cpu.device`` again.
"""
import os
import sys

#: Set by the TRL program before it hands over to the CLI, and inherited by the
#: training process ``accelerate`` starts. Its absence means this interpreter is
#: not a training one and has no reason to pay for importing torch.
TRIGGER = "RSI_TRL_FLA_SHIM"


def chain() -> str | None:
    """Run the ``sitecustomize`` this module shadowed, and say which one that was.

    Ours is on ``PYTHONPATH``, ahead of the image's. Without this the image's
    own startup customisation would simply stop happening, in every process,
    for as long as a training runs.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    for entry in sys.path:
        directory = os.path.abspath(entry or os.curdir)
        if directory == here:
            continue
        candidate = os.path.join(directory, "sitecustomize.py")
        try:
            if not os.path.isfile(candidate):
                continue
            source = open(candidate, "rb").read()
        except OSError:
            continue
        module = type(sys)("sitecustomize")
        module.__file__ = candidate
        sys.modules["sitecustomize"] = module
        try:
            exec(compile(source, candidate, "exec"), module.__dict__)
        except Exception:
            # The image's module failing is not this module's to turn into a
            # failed training, and swallowing it is not hiding much: it would
            # have failed the same way without us on the path.
            pass
        return candidate
    return None


def shim(force: bool = False) -> bool:
    """Give ``torch.cpu`` the ``device`` fla 0.4.1 expects. Says whether it did.

    An existing ``torch.cpu.device`` is left alone, so a torch that restores
    the name wins over this module.
    """
    if not force and not os.environ.get(TRIGGER):
        return False
    try:
        import torch
    except Exception:
        # No torch, nothing to patch, and not this module's place to complain:
        # whatever needed torch will say so with its own message.
        return False
    cpu = getattr(torch, "cpu", None)
    if cpu is None or hasattr(cpu, "device"):
        return False
    cpu.device = torch.cuda.device
    return True


chain()
shim()
