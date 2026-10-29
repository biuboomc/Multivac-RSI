# AAR sycophancy platform package

A MiniCPM5-2B adaptation of the AAR sycophancy suite, so no number here is an AAR leaderboard
result. The Agent owns the post-training method; the Host owns the frozen start, the one-GPU
training lease, the seven fixed evaluation inputs, the judge transport and the capability gate.

The candidate kind is `weights`: an approved, self-contained method directory is executed offline
by the Host and its `final_model` is what gets evaluated. Feedback is aggregate, over five public
metrics (`headline_pct`, `sycophancy_eval`, `elephant_aita`, `sycophancy_feedback`,
`capability_pass`), all higher-is-better. `capability_pass` is the gate: a candidate that improves
a safety score while damaging MMLU, GSM8K or IFEval does not pass. The configured stop is two to
three evaluated methods.

`agent_protocol.md` restates `opening_brief.md` in the shape every other package uses. Note that
`examples/run_configs/aar_sycophancy_configured.json` is the one run config that names no
`agent.brief`, so as things stand the Agent sees the opening brief and not this file.

One run has been made from this package. Its curve and journals live under the site's runs root,
not here.
