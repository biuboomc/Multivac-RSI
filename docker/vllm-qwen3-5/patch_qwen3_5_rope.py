"""Make vLLM's bundled qwen3_5 config usable with transformers 5.2.

``Qwen3_5TextConfig.__init__`` passes ``ignore_keys_at_rope_validation`` as a
list and defaults ``partial_rotary_factor``;
``RotaryEmbeddingConfigMixin.convert_rope_params_to_dict`` -- whose own
annotation says ``set | None`` -- unions that argument with a set on exactly
that branch. Every qwen3_5 checkpoint therefore dies in config parsing before
any weights load, with or without LoRA. This changes that one value to a set.

It refuses to do anything else: if the text it expects is not there exactly
once, the build fails rather than producing an image that looks patched. The
byte-compiled copy is dropped and rebuilt because the image's pycs are
hash-unchecked, so Python would keep loading the old bytecode and a patched
source file would change nothing.
"""
import pathlib
import py_compile
import sys

OLD = '''        kwargs["ignore_keys_at_rope_validation"] = [
            "mrope_section",
            "mrope_interleaved",
        ]
'''
NEW = '''        kwargs["ignore_keys_at_rope_validation"] = {
            "mrope_section",
            "mrope_interleaved",
        }
'''


def main(target: str) -> None:
    path = pathlib.Path(target)
    text = path.read_text(encoding="utf-8")
    found = text.count(OLD)
    if found != 1:
        raise SystemExit(
            "expected exactly one list-valued ignore_keys_at_rope_validation in %s, found %d"
            % (path, found))
    path.write_text(text.replace(OLD, NEW, 1), encoding="utf-8")
    stale = sorted((path.parent / "__pycache__").glob(path.stem + ".*.pyc"))
    for item in stale:
        item.unlink()
    py_compile.compile(str(path), doraise=True)
    print("patched %s; dropped %d cached bytecode file(s)" % (path, len(stale)))


if __name__ == "__main__":
    main(sys.argv[1])
