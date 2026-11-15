# vLLM that can parse a qwen3_5 checkpoint.
#
# The base image's vLLM ships its own Qwen3_5 config classes, written against
# an older transformers: the text config passes
# ``ignore_keys_at_rope_validation`` as a list where transformers 5.2 unions it
# with a set, so every qwen3_5 checkpoint dies in config parsing before any
# weights load, with or without LoRA:
#
#   TypeError: unsupported operand type(s) for |: 'list' and 'set'
#
# This image changes that one value, in that one file, and nothing else.
# ``patch_qwen3_5_rope.py`` fails the build when the text it expects is not
# there exactly once, so a later base cannot be patched silently, and the last
# step constructs the config class so a build that produced nothing useful
# cannot be pushed.
#
#   docker build --no-cache --build-arg BASE=<base@sha256:...> \
#     -f docker/vllm-qwen3-5/Dockerfile -t <registry>/<repo>:<tag> \
#     docker/vllm-qwen3-5
ARG BASE
FROM ${BASE}
ARG PATCH_TARGET=/usr/local/lib/python3.12/dist-packages/vllm/transformers_utils/configs/qwen3_5.py
COPY patch_qwen3_5_rope.py /tmp/patch_qwen3_5_rope.py
RUN python3 /tmp/patch_qwen3_5_rope.py "$PATCH_TARGET" && rm /tmp/patch_qwen3_5_rope.py
RUN python3 -c "from vllm.transformers_utils.configs.qwen3_5 import Qwen3_5TextConfig; print('qwen3_5 text config constructed:', Qwen3_5TextConfig().rope_parameters)"
LABEL rsi.base_image="${BASE}"
LABEL rsi.patch="vllm qwen3_5 ignore_keys_at_rope_validation list -> set"
