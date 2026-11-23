# What this run asks of you: the weights behind the pKa answers

Your candidate is a **LoRA adapter** over the model that drives you. The harness
is this generation's and fixed: a read-only copy is at `self/harness`, and it is
not yours to change. Each candidate you submit is served over the pristine base
on a GPU of its own, one fresh DSH session per instance writes that instance's
`answer.json`, and the checker scores it. The comparison arm is the pristine
base under the same harness, so the only difference between the two numbers is
the adapter.

Interface: `multivac-rsi train describe` tells you the recipe and which of its
fields you may change; `train.submit` / `train.wait` take a data snapshot and
return an adapter; `multivac-rsi train evaluate <request id> --attempt-id <id>`
submits it.

## The data is yours to make

Nothing is prepared for you, and what you have is narrower than it looks. You
see the `instance.json` of the instances in `dev` and `practice` -- the buffers,
their pH values, the wavelength range -- the session brief those sessions are
given, and the per-instance feedback your own submitted attempts return. You do
**not** receive the spectrum images: this run declines that channel for you, on
purpose. An earlier run of this task spent itself writing a PNG decoder instead
of doing its job, and a decoder would not help you anyway -- the tool that reads
an image is not in your own session's toolset. There is no reference pKa in your
workspace either: the checker holds it.

So the answers in your training data are ones **you** judge good, and the only
instrument you have for judging them is the run itself: generate answers through
your own Driver for the instances you can see, submit an attempt, and read what
comes back per instance. That feedback, and the spread between the answers you
generated, is your signal. A row whose answer you cannot defend from something
the run told you is a row that teaches the model your guess.

Write the examples the way a session is asked at evaluation time: the prompt a
session gets, and the fenced JSON answer you want back. Put them in `data/` as
`.jsonl`, one JSON object per line, with either a `messages` field or `prompt`
plus `completion`.

## Four things that are not yours to change

**Rows are text. No spectra in a row.** A session reads nine spectrum images;
one image is 3570x2370 pixels, and nine of them in a single row come to tens of
thousands of tokens before any text. A row longer than the training length does
not get shortened and does not get dropped quietly -- this recipe states
`max_dropped_fraction: 0.0`, so **one over-length row fails the whole job**, and
you will have spent the lease to find out. There is a second reason, which is
the one that matters: the adapter is applied to the language model only, so no
amount of image data in your rows can change how the spectra are read. What you
can teach is the reasoning after the reading -- the numbers a session extracted,
the fit, the arithmetic that turns them into a pKa, the shape of the answer.

**Thinking stays in, in its served form.** Evaluated sessions run with thinking
on, so a session's reply is a reasoning block and then the answer, and a
training row keeps that reply as the model's own chat template emits it: the
`<think>...</think>` block, then the answer. The API you read it through hands
you the two apart -- the reasoning arrives as `reasoning_content` and the
`content` you get back has the `<think>` block stripped out -- so a row built
from `content` alone teaches the model to answer with no thinking at all, while
every evaluation of it runs with thinking on. Put the two back together.

**Same decoding.** Generate through this run's own Driver and set no sampling
parameters of your own. The Driver and the evaluation server both read the
model's own generation config, so leaving sampling alone is what keeps the data
and the measurement on one decoding.

**Never name an instance you have not seen.** The splits no Agent sees are
registered with this run's training guard by their instance ids, as exact text,
and every file of your data snapshot is checked against them before a training
lease is requested. A row that carries one of those ids is refused -- the
refusal names the file and that it matched an id, never the value -- and the
attempt is spent. Write about the instances you have; do not guess at the names
of the ones you do not.

## The length

A training sequence may be up to **40960** tokens: an 8192 token allowance for
the prompt plus the whole 32768 tokens an evaluated session is allowed to
produce. The prompt a session really gets is about 1721 tokens (the brief, this
generation's harness and the instance's `instance.json`), so the allowance is
there for what you add -- the numbers you extracted from the spectra, your
intermediate fit, the worked arithmetic. Keep one row inside it. Say how many
rows you had to leave out in the `--rationale` of the attempt that job feeds,
so the count sits in the run's record beside the score.

`max_length` is fixed at that value and is not in `mutable_fields`: it is the
alignment between what you train on and what you are measured on, not a knob.
What you may change, `train describe` lists: the learning rate, the number of
epochs, the LoRA alpha, the batch size and the gradient accumulation.
