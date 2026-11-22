"""Turn a *mirrored* framework-image receipt into a committable record.

``scripts/sanitise_image_receipts.py`` writes the record for images this
deployment built: every entry there carries ``locked_wheels`` and a
``requirements_sha256``, and ``tests/test_library_catalog.py`` requires both of
them to be real. A mirror has neither. Nothing was resolved, locked or built:
somebody else's published image was copied, byte for byte, from the registry
they publish it in into the one this cluster can pull from, because
``ExistingFrameworkImageSpec`` probes a digest and never pulls or pushes on the
platform's behalf, so the digest it is handed has to be one the cluster can
already reach.

That is a weaker claim than a lock, and writing it into the locked record would
have made it look like a stronger one. So it gets its own file, and the file
says what the mirror does and does not establish.

    python3 scripts/sanitise_mirrored_image.py \\
        /path/to/runtime/framework_images/20261104 \\
        docs/evidence/2026-11-04-mirrored-images.json

The registry is scrubbed exactly as the other record scrubs it, by the same
two functions, so the two read alike and neither can carry a site value.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from sanitise_image_receipts import PLACEHOLDER, one_image, scrub  # noqa: E402
from site_leak_check import site_profiles  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from multivac_rsi import library_catalog  # noqa: E402

#: One row per mirrored image: the catalogued library, the receipt stem, the
#: distribution whose version the descriptor pins, the product version and
#: where it was read, the digest in the registry it was mirrored *from*, and
#: what the mirror does not establish.
MIRRORED: tuple[tuple[str, str, str, str, str, str, tuple[str, ...]], ...] = (
    (
        "tgi", "tgi_334", "text-generation-server",
        "3.3.4",
        "text-generation-launcher --version, run inside the pulled image before the push",
        "ghcr.io/huggingface/text-generation-inference@sha256:"
        "6d9a534ccce274fdbcc3b8a78ca9e98d2b29d72ce14db6b96ad69863703a3804",
        (
            "nothing here is wheel-locked: no requirements were resolved and no"
            " wheelhouse was built, so this record carries no requirements_sha256"
            " and no wheel digests, and it is not evidence that the image could be"
            " rebuilt from an index",
            "the two digests differ because the push rewrote the manifest: the"
            " source is an OCI index and docker converted it, so the content is the"
            " same image and the digest is not the same string -- only the mirrored"
            " one can be handed to a lease",
        ),
    ),
)

def site_values() -> list[str]:
    """Every string a local site profile claims, longest first.

    Deliberately not ``sanitise_image_receipts.site_values``: that one reads a
    fixed ``examples/sites/pjlab_h_cluster.json``, which the 2026-10-30 history
    scrub removed, so it now exits before it scrubs anything. This asks
    ``site_leak_check`` where the profiles are, which is the same answer the
    pre-commit check uses, so a value this misses is a value that check misses
    too.
    """
    profiles = site_profiles(Path(__file__).parents[1])
    if not profiles:
        raise SystemExit("no site profile found; nothing to sanitise against")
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

    for profile in profiles:
        walk(json.loads(profile.read_text(encoding="utf-8")))
    return sorted((value for value in found if len(value) >= 8), key=len, reverse=True)


#: What a mirror DOES establish, in the words of the thing that checked it.
ESTABLISHED = (
    "prepare ran ExistingFrameworkImageSpec against the mirrored digest and read"
    " every version in the descriptor back out of that digest, refusing the image"
    " if one differed, so the packages below are the mirrored image's own",
    "the descriptor's smoke_command ran in the mirrored digest, so the product"
    " binary starts there and reports its own version",
)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    source, output = Path(argv[1]), Path(argv[2])
    values = site_values()
    records = []
    for identifier, stem, distribution, product, product_read, origin, not_yet in MIRRORED:
        item = library_catalog.entry(identifier)
        receipt, image = one_image(source, stem, distribution, values)
        if image.get("source") != "prebuilt_verified":
            raise SystemExit("%s is not a prebuilt verification: %r" % (stem, image.get("source")))
        if "@sha256:" not in origin or origin.startswith(PLACEHOLDER):
            raise SystemExit("%s names no source digest" % stem)
        records.append({
            "library": item.id,
            "role": item.role,
            "project": item.project,
            "adapter": image["adapter"],
            "image": image["image"],
            "mirrored_from": origin,
            "python": image["python"],
            "version_package": image["version_package"],
            "packages": image["packages"],
            "product_version": product,
            "product_version_read_from": product_read,
            "configuration_sha256": receipt["configuration_sha256"],
            "established": list(ESTABLISHED),
            "not_yet": list(not_yet),
        })
    body = {"schema_version": "multivac_rsi.mirrored_images.v1", "images": records}
    text = json.dumps(body, indent=2, sort_keys=True) + "\n"
    for value in values:
        if value in text:
            raise SystemExit("a site value survived sanitising")
    output.write_text(scrub(text, values), encoding="utf-8")
    print("wrote %s: %d image(s)" % (output, len(records)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
