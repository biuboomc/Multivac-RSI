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
not prove the library can do its job in that image: ``deepspeed`` sits in the
shared training image at exactly its locked version and still cannot bring up
a process group there, for want of a compiler. So each record carries a
``not_yet`` list, the three images that had to carry something pip cannot
install also carry the output of a real run inside the pinned digest, and the
catalog is moved by hand.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from multivac_rsi import library_catalog  # noqa: E402

ROOT = Path(__file__).parents[1]
SITE = ROOT / "examples/sites/pjlab_h_cluster.json"
#: What a real registry reference is rewritten to. The same placeholder the
#: first framework-image record used, so the two read alike.
PLACEHOLDER = "registry.example/project-gpu/account_images"

#: Which catalogued library each ``prepare`` receipt is evidence for, and the
#: distribution name that carries its version. One receipt can serve several
#: libraries: the shared training image carries both of the base components
#: below.
#:
#: ``deepspeed`` is deliberately absent from this table. The training image
#: carries its locked wheel and the probe confirmed 0.19.9, but that image has
#: no ``g++`` and no ``libgomp1``, so it cannot bring up a process group. It is
#: covered by ``PREBUILT`` instead, from an image that can.
#: The fourth field names a sibling ``<stem>_smoke.json`` holding the output of
#: a real run inside the pinned digest, or is empty when the image was only
#: probed. An entry that has one says less in ``not_yet``, because more is known.
COVERAGE: tuple[tuple[str, str, str, str], ...] = (
    ("deepeval", "deepeval_432", "deepeval", ""),
    ("evalscope", "evalscope_1141", "evalscope", ""),
    ("genai_perf", "genai_perf_0016", "genai-perf", ""),
    ("guidellm", "guidellm_081", "guidellm", ""),
    ("lighteval", "lighteval_0130", "lighteval", ""),
    ("llama_cpp", "llama_cpp_0336", "llama-cpp-python", ""),
    ("opencompass", "opencompass_054", "opencompass", ""),
    ("ragas", "ragas_043", "ragas", ""),
    ("swebench", "swebench_502", "swebench", ""),
    ("peft", "training_base_20261031", "peft", ""),
    ("accelerate", "training_base_20261031", "accelerate", ""),
    ("trl", "trl_1171", "trl", ""),
    ("mlx_lm", "mlx_lm_0322", "mlx-lm", "mlx_lm"),
    ("tau_bench", "tau_bench_010", "tau-bench", "tau_bench"),
)

#: What is still missing for every one of these, whatever the library.
COMMON_NOT_YET = (
    "no platform adapter: no entry point, so a run configuration cannot select it by name",
    "the image was probed for its package versions, not exercised -- the real result"
    " behind this library was measured from the same lock outside this image",
)

#: The three libraries whose images carry something pip cannot install, so
#: ``FrameworkImageSpec`` cannot describe them: it takes pip distributions only.
#: Each was built, pushed digest-pinned, and then verified through
#: ``ExistingFrameworkImageSpec`` (``kind: "prebuilt"``), which probes the
#: digest without rebuilding. Unlike the twelve above, each was also *run*
#: inside the pinned digest -- the receipt's sibling ``<name>_smoke.json`` is
#: that run's own output -- so their ``not_yet`` is shorter.
#:
#: Fields: catalog id, receipt stem, distribution, smoke file stem, and what
#: the image carries beyond the lock.
PREBUILT: tuple[tuple[str, str, str, str, tuple[str, ...]], ...] = (
    ("deepspeed", "deepspeed_existing", "deepspeed", "deepspeed", (
        "g++ 14.2.0 and libgomp1, from the distribution's own packages",
    )),
    ("ollama", "ollama_existing", "ollama", "ollama", (
        "the ollama server v0.40.13 under /opt/ollama -- a 1.5GB tar.zst, not a wheel,"
        " versioned separately from the python client",
    )),
    ("browsergym", "browsergym_existing", "browsergym", "browsergym", (
        "the distribution's chromium package, installed for its runtime libraries and"
        " deliberately kept: purging it takes libgobject-2.0.so.0 with it and"
        " playwright's own chrome then exits 127",
        "playwright's pinned chromium build under /opt/pw/chromium-1117, which"
        " `playwright install chromium` downloads and `install --with-deps` cannot"
        " place on this base -- it names Debian 12 packages and the base is Debian 13",
    )),
)

#: What is still missing for the three, now that each has run in its image.
PREBUILT_NOT_YET = (
    "no platform adapter: no entry point, so a run configuration cannot select it by name",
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


def one_image(source: Path, stem: str, distribution: str, values: list[str]) -> tuple[dict, dict]:
    """The receipt and its single image, with the registry already scrubbed."""
    receipt = json.loads((source / (stem + ".json")).read_text(encoding="utf-8"))
    images = list(receipt["images"])
    if len(images) != 1:
        raise SystemExit("%s holds %d images; expected one" % (stem, len(images)))
    image = dict(images[0])
    if distribution not in image["packages"]:
        raise SystemExit("%s does not carry %s" % (stem, distribution))
    digest = scrub(image["image"], values)
    if "@sha256:" not in digest:
        raise SystemExit("%s was not pushed by digest: %r" % (stem, digest))
    if not digest.startswith(PLACEHOLDER + "@"):
        raise SystemExit("%s still names a registry this record may not carry: %r"
                         % (stem, digest))
    image["image"] = digest
    return receipt, image


def prebuilt_records(source: Path, values: list[str], locks: dict) -> list[dict]:
    """The three whose images carry something pip cannot install."""
    records = []
    for identifier, stem, distribution, smoke_stem, non_pip in PREBUILT:
        item = library_catalog.entry(identifier)
        receipt, image = one_image(source, stem, distribution, values)
        if image.get("source") != "prebuilt_verified":
            raise SystemExit("%s is not a prebuilt verification: %r"
                             % (stem, image.get("source")))
        lock = locks.get(identifier)
        if lock is None:
            raise SystemExit("%s has no lock record to take its wheel count from" % identifier)
        smoke_path = source / (smoke_stem + "_smoke.json")
        measured = json.loads(smoke_path.read_text(encoding="utf-8"))
        records.append({
            "id": identifier,
            "status": item.status,
            "verified": "prebuilt",
            "version": lock["version"],
            "distribution": distribution,
            "role": image["role"],
            "adapter": image["adapter"],
            "descriptor": "examples/framework_images/pjlab_%s.json" % stem,
            "receipt": "runtime/framework_images/%s/%s.json" % (source.name, stem),
            "smoke_output": "runtime/framework_images/%s/%s_smoke.json" % (source.name, smoke_stem),
            # The wheels came from the same offline lock the lock record
            # describes; this image adds to it rather than replacing it.
            "base_image": lock["base_image"],
            "image": image["image"],
            "locked_wheels": lock["locked_wheels"],
            "requirements_sha256": lock["requirements_sha256"],
            "builder_sha256": receipt["builder_sha256"],
            "configuration_sha256": receipt["configuration_sha256"],
            "probed_packages": image["packages"],
            "smoke_command": image.get("smoke_command", []),
            "carries_beyond_the_lock": list(non_pip),
            "measured_in_this_digest": measured,
            "not_yet": list(PREBUILT_NOT_YET),
        })
    return records


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        raise SystemExit(__doc__.strip().splitlines()[0])
    source, target = Path(argv[0]), Path(argv[1])
    values = site_values()
    locks = {item["id"]: item for item in json.loads(
        (ROOT / "docs/evidence/2026-10-31-library-locks.json").read_text(encoding="utf-8")
    )["libraries"]}

    records = []
    for identifier, stem, distribution, smoke_stem in COVERAGE:
        item = library_catalog.entry(identifier)
        receipt, image = one_image(source, stem, distribution, values)
        extra: dict[str, object] = {}
        if smoke_stem:
            extra["smoke_output"] = "runtime/framework_images/%s/%s_smoke.json" % (
                source.name, smoke_stem)
            extra["measured_in_this_digest"] = json.loads(
                (source / (smoke_stem + "_smoke.json")).read_text(encoding="utf-8"))
        records.append({
            "id": identifier,
            "status": item.status,
            "verified": "prepared",
            **extra,
            "version": image["packages"][distribution],
            "distribution": distribution,
            "role": image["role"],
            "adapter": image["adapter"],
            "descriptor": "examples/framework_images/pjlab_%s.json" % stem,
            "receipt": "runtime/framework_images/%s/%s.json" % (source.name, stem),
            "base_image": image["base_image"],
            "image": image["image"],
            "locked_wheels": len(image.get("wheel_sha256", {})),
            "requirements_sha256": image["requirements_sha256"],
            "builder_sha256": receipt["builder_sha256"],
            "configuration_sha256": receipt["configuration_sha256"],
            "probed_packages": image["packages"],
            "smoke_command": image.get("smoke_command", []),
            "not_yet": list(PREBUILT_NOT_YET if smoke_stem else COMMON_NOT_YET),
        })
    records += prebuilt_records(source, values, locks)

    record = {
        "schema_version": 1,
        "prepared": source.name,
        "what_this_is": "all fifteen locked libraries now have a digest-pinned image, built"
                        " and pushed on 2026-10-31. Every record names the digest its"
                        " versions were read out of; none of them claims an adapter."
                        " Two kinds, and the difference matters: verified=prepared means"
                        " prepare built, pushed and probed the image in one step, reading"
                        " every distribution version back out of the pushed image with"
                        " importlib.metadata and refusing it if one differed from the"
                        " descriptor. verified=prebuilt means the image carries something"
                        " pip cannot install, so FrameworkImageSpec could not describe it"
                        " (it takes pip distributions only); it was built separately, pushed"
                        " digest-pinned, and checked through ExistingFrameworkImageSpec,"
                        " which probes a digest without building or pushing. The three"
                        " prebuilt ones were additionally run inside the pinned digest --"
                        " measured_in_this_digest is that run's own output, captured with"
                        " no network at all -- which the twelve prepared ones were not.",
        "registry": "the operator's own image repository -- the same one the worker image"
                    " lives in, not a shared project repository. Rewritten here as "
                    + PLACEHOLDER + "; the digests are real.",
        "receipts": "the unsanitised receipts stay outside git, in the runtime directory"
                    " named by each record's receipt field.",
        "lock_record": "docs/evidence/2026-10-31-library-locks.json",
        "read_carefully": {
            "deepspeed_appears_twice": "the shared training image (verified=prepared, the"
                                       " peft and accelerate records) also carries deepspeed"
                                       " 0.19.9 and the probe confirmed that version there."
                                       " deepspeed's own record is the prebuilt one, because"
                                       " the training image has no g++ and no libgomp1, and"
                                       " on a CPU accelerator deepspeed JIT-builds"
                                       " deepspeed_shm_comm when the process group comes up."
                                       " The ZeRO run below is in the image that has both.",
            "an_image_is_not_an_adapter": "image_prepared is as far as any of these goes."
                                          " None has an entry point, so no run configuration"
                                          " can select one by name, and none counts towards"
                                          " the adapted totals in docs/DELIVERY_STATE.md.",
        },
        "images": records,
    }
    text = json.dumps(record, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    leaked = [value for value in values if value in text]
    if leaked:
        raise SystemExit("refusing to write: the record still carries %d site value(s)"
                         % len(leaked))
    target.write_text(text, encoding="utf-8")
    stems = {stem for _i, stem, _d, _s in COVERAGE} | {stem for _i, stem, _d, _s, _n in PREBUILT}
    print("wrote %s: %d libraries over %d receipts (%d prepared, %d prebuilt)"
          % (target, len(records), len(stems), len(COVERAGE), len(PREBUILT)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
