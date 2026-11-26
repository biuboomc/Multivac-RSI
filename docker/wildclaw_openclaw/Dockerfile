# The WildClawBench OpenClaw task image, with every grader dependency carried.
#
# Why: the evaluator grades in a fresh verifier container, and in that
# container `pip install` cannot reach an index. 6 of the 12 held-out units and
# 1 of the 6 gate units of acc15s-wcw-1125a died there, which left no unit
# scored by both the candidate pass and its base pass and failed the run's
# finalization.
#
# What actually blocks pip: this base image carries
# `http_proxy=https_proxy=<an address that does not exist in this deployment>`
# in its own Config.Env, and pip is the only tool in the image that reads those
# variables -- which is why npm and apt warmups succeeded in the same runs
# while every pip one timed out after 15 s per connection. The target
# container's warmup does not hit it, because the runner's task environment
# file clears those variables; `_install_grader_dependencies` is the one
# network step that does not source that file.
#
# That proxy is deliberately left in place here. It is what makes grading
# hermetic: with every requirement satisfied, upstream's own `pip install
# <name>` prints "Requirement already satisfied" and exits 0 without
# contacting an index, and anything not satisfied fails loudly instead of
# quietly reaching the internet from inside a graded task. Nothing upstream is
# edited: the warmup text still runs, it just becomes a no-op.
#
# The same proxy means this build cannot reach an index either, so the build is
# offline by construction: prepare_offline_context.sh stages the wheels and the
# browsers with the control host's own pip, and every step here runs with
# --no-index. See examples/task_packages/wildclawbench_openclaw/
# development_records/01_OFFLINE_GRADING.md for the measurements.
#
# Build, verify, push and record the digest with build_and_push.sh.
ARG BASE
FROM ${BASE}

# One layer per concern, so a package diff against the replaced image reads.
COPY requirements.txt /opt/rsi-wildclaw-grader-deps/requirements.txt
COPY wheels /opt/rsi-wildclaw-grader-deps/wheels
RUN python3 -m pip install --no-cache-dir --no-index \
      --find-links /opt/rsi-wildclaw-grader-deps/wheels \
      -r /opt/rsi-wildclaw-grader-deps/requirements.txt

# `playwright install chromium` is upstream's second warmup line for
# 05_Creative_Synthesis_task_8_repo_to_homepage, and it calls the console
# script, not the module -- that line is what produced the one
# `container exec failed (exit 127): playwright: command not found`. The
# browser build the installed playwright asks for is staged in the context by
# prepare_offline_context.sh, so the line below downloads nothing; it is the
# assertion that the task's own line will exit 0, made here rather than
# discovered as an exit 127 inside a graded task.
COPY ms-playwright /root/.cache/ms-playwright
RUN playwright install chromium \
 && playwright --version \
 && test -x "$(command -v playwright)"

# Deliberately NOT satisfied here: the two SAM3 tasks (02_Code_Intelligence
# tasks 1 and 2) warm up with
#   ~/miniconda3/envs/eval/bin/pip install numpy==1.26.4 opencv-python==4.9.0.80
# That line does not match the evaluator's PIP_WARMUP pattern, so it never runs
# in the verifier -- only in the target container, where the proxy is cleared
# and it reaches an index. Measured: 02_Code_Intelligence_task_1_sam3_inference
# was scored in all three gate passes of acc15s-wcw-1125a, so that warmup
# already works. Pre-satisfying it would mean downgrading that environment's
# numpy 2.4.3 to 1.26.4 and opencv 4.13.0.92 to 4.9.0.80 for every task, which
# is a regression for everything else in it.
