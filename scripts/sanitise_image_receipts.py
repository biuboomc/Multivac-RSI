"""Turn framework-image preparation receipts into a committable evidence record.

A real receipt names the deployment: its ``image`` is a digest in this site's
own registry, and that string is a site value, so the receipt itself can never
be committed (``scripts/site_leak_check.py`` would refuse it, and should). The
digest is not a site value -- it is content -- so what has to go is the
repository in front of it, and nothing else: an evidence record that dropped
the digest would stop being evidence.

So this reads the receipts from the runtime directory they land in, replaces
every string the site profile claims with the placeholder
``docs/evidence/2026-10-12-framework-images.json`` already uses, checks that no
site value survived, and writes one record per catalogued library.

    python3 scripts/sanitise_image_receipts.py \\
        /path/to/runtime/framework_images/20261031 \\
        docs/evidence/2026-10-31-framework-images-pushed.json

What it does not do is decide a status. A receipt proves that a digest-pinned
image carries a distribution at an exact version, because ``prepare`` probes
every version in the descriptor and refuses the image if one differs. It does
not prove the library can do its job in that image -- ``deepspeed`` is in one
of these images at the locked version and still cannot bring up a process
group there, for want of a compiler -- so each record carries a ``not_yet``
list and the catalog is moved by hand.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from rsiplat import library_catalog  # noqa: E402

ROOT = Path(__file__).parents[1]
SITE = ROOT / "examples/sites/pjlab_h_cluster.json"
#: What a real registry reference is rewritten to. The same placeholder the
#: first framework-image record used, so the two read alike.
PLACEHOLDER = "registry.example/project-gpu/account_images"

#: Which catalogued library each receipt is evidence for, and the distribution
#: name that carries its version. One receipt can serve several libraries: the
#: shared training image carries both of the base components below.
#:
#: ``deepspeed`` is deliberately absent. The training image carries its locked
#: wheel and the probe confirmed 0.19.9, but the result in the lock record was
#: measured in an image with ``g++`` and ``libgomp1`` added, and this image has
#: neither, so claiming it here would claim more than was run.
COVERAGE: tuple[tuple[str, str, str], ...] = (
    ("deepeval", "deepeval_432", "deepeval"),
    ("evalscope", "evalscope_1141", "evalscope"),
    ("genai_perf", "genai_perf_0016", "genai-perf"),
    ("guidellm", "guidellm_081", "guidellm"),
    ("lighteval", "lighteval_0130", "lighteval"),
    ("llama_cpp", "llama_cpp_0336", "llama-cpp-python"),
    ("opencompass", "opencompass_054", "opencompass"),
    ("ragas", "ragas_043", "ragas"),
    ("swebench", "swebench_502", "swebench"),
    ("peft", "training_base_20261031", "peft"),
    ("accelerate", "training_base_20261031", "accelerate"),
    ("trl", "trl_1171", "trl"),
)

#: What is still missing for every one of these, whatever the library.
COMMON_NOT_YET = (
    "no platform adapter: no entry point, so a run configuration cannot select it by name",
    "the image was probed for its package versions, not exercised -- the real result"
    " behind this library was measured from the same lock outside this image",
)


def site_values() -> list[str]:
    """Every string the site profile claims, longest first so the longest wins."""
    if not SITE.is_file():
        raise SystemExit("no site profile at %s; nothing to sanitise against" % SITE)
    found: set[str] = set()

    def walk(value):
        if isinstance(value, str):
            found.add(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)

    walk(json.loads(SITE.read_text(encoding="utf-8")))
    return sorted((value for value in found if len(value) >= 8), key=len, reverse=True)


def scrub(text: str, values: list[str]) -> str:
    for value in values:
        text = text.replace(value, PLACEHOLDER)
    return text


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        raise SystemExit(__doc__.strip().splitlines()[0])
    source, target = Path(argv[0]), Path(argv[1])
    values = site_values()

    records = []
    for identifier, stem, distribution in COVERAGE:
        item = library_catalog.entry(identifier)
        receipt = json.loads((source / (stem + ".json")).read_text(encoding="utf-8"))
        images = [image for image in receipt["images"]]
        if len(images) != 1:
            raise SystemExit("%s holds %d images; expected one" % (stem, len(images)))
        image = images[0]
        if distribution not in image["packages"]:
            raise SystemExit("%s does not carry %s" % (stem, distribution))
        digest = scrub(image["image"], values)
        if "@sha256:" not in digest:
            raise SystemExit("%s was not pushed by digest: %r" % (stem, digest))
        if not digest.startswith(PLACEHOLDER + "@"):
            raise SystemExit("%s still names a registry this record may not carry: %r"
                             % (stem, digest))
        records.append({
            "id": identifier,
            "status": item.status,
            "version": image["packages"][distribution],
            "distribution": distribution,
            "role": image["role"],
            "adapter": image["adapter"],
            "descriptor": "examples/framework_images/pjlab_%s.json" % stem,
            "receipt": "runtime/framework_images/%s/%s.json" % (source.name, stem),
            "base_image": image["base_image"],
            "image": digest,
            "locked_wheels": len(image.get("wheel_sha256", {})),
            "requirements_sha256": image["requirements_sha256"],
            "builder_sha256": receipt["builder_sha256"],
            "configuration_sha256": receipt["configuration_sha256"],
            "probed_packages": image["packages"],
            "smoke_command": image.get("smoke_command", []),
            "not_yet": list(COMMON_NOT_YET),
        })

    record = {
        "schema_version": 1,
        "prepared": source.name,
        "what_this_is": "the twelve locked libraries whose images were built, pushed and"
                        " probed on 2026-10-31. prepare does build, push and probe in one"
                        " step: it reads every distribution version back out of the pushed"
                        " image with importlib.metadata and refuses the image if one differs"
                        " from the descriptor, so each digest below is an image that really"
                        " carries the versions beside it.",
        "registry": "the operator's own image repository -- the same one the worker image"
                    " lives in, not a shared project repository. Rewritten here as "
                    + PLACEHOLDER + "; the digests are real.",
        "receipts": "the unsanitised receipts stay outside git, in the runtime directory"
                    " named by each record's receipt field.",
        "lock_record": "docs/evidence/2026-10-31-library-locks.json",
        "not_claimed": {
            "deepspeed": "the training image below carries deepspeed 0.19.9 and the probe"
                         " confirmed that version, so it would pass for image_prepared on the"
                         " letter of the status. It is deliberately left at library_locked"
                         " anyway: on a CPU accelerator deepspeed JIT-builds"
                         " deepspeed_shm_comm when the process group comes up, this image has"
                         " no g++ and no libgomp1, and the ZeRO result in the lock record was"
                         " measured in a derived image that had both. Claiming it from this"
                         " receipt would claim an image that cannot run it.",
        },
        "images": records,
    }
    text = json.dumps(record, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    leaked = [value for value in values if value in text]
    if leaked:
        raise SystemExit("refusing to write: the record still carries %d site value(s)"
                         % len(leaked))
    target.write_text(text, encoding="utf-8")
    print("wrote %s: %d libraries over %d receipts"
          % (target, len(records), len({stem for _i, stem, _d in COVERAGE})))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
