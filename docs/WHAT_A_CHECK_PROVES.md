# What a Check Actually Proves

"Check passed" appears everywhere across the platform: `--check` / `--check-plugins`,
configuration validation, preflight checks, and ownership verdicts. Their entire value depends on
one question: **what passing actually means**.
In practice, the assumption that "check passed = this run can run to completion" fails in three
distinct ways, and all three look identical from the outside:
**a green check, followed by a run that terminates mid-round.**

They are documented separately because catching each one requires asking a different question.

## 1. The Condition Is Too Weak

The check verifies a subset of the necessary conditions rather than the necessary conditions
themselves.

* `--check-plugins` proves that configuration parses, checks the concurrency ceiling
  (`concurrency ≤ 4`), and validates `max_concurrent_leases`; it does **not** prove the **total**
  number of leases—production code never checked it, and that bound existed only inside a single
  test. **A concurrency ceiling and a total count are two different quantities**; checking the
  former does not check the latter.
* `_owner_lock` previously asked only "can the lock be acquired?", never "within how long?".
  Calling `flock(LOCK_EX)` without `LOCK_NB` has no "cannot" outcome at all—only "not yet."

**How to spot it**: Ask, "Whenever this check fails, would the run necessarily fail? Conversely,
whenever the run fails, would this check necessarily have failed?" If the converse fails, the
condition is too weak.

## 2. The Check's Model Is Not the Runtime's Model

The check computes **one** number while the runtime acts according to **another**. **This is the
hardest failure mode to catch because the check looks like it is computing the right thing.**

* `lease_wall_requirement` budgeted one warmup timeout per problem, whereas the runtime applies
  one timeout **per warmup line** plus 3 `pip` retries with backoff—pushing actual wall time past
  four times the estimate. The check passes, and the lease still expires mid-round.
* `owner_verdict` treated "a PID still exists" as "that controller is still alive." PID existence
  proves only that the PID has not been recycled; **it proves zero progress**, making "driving a
  5-hour session" and "wedged forever on an unbounded lock" look identical. The only evidence of
  progress is something the process **writes down itself**—a heartbeat.

**The structural defense is not "keeping them in sync," it is sharing the exact same function**:
the check and the runtime must call the same estimator with the same inputs. Where that is
impossible (an estimator cannot evaluate loops inside plugin code), the runtime must record
**actual consumption** so checks can calibrate against real runs—otherwise the two models will
inevitably drift apart.

**How to spot it**: Ask, "Is the code that actually performs this at runtime the exact same code
that estimates it during the check?"

## 3. The Answer Can Go Stale

True at check time, false by launch time. Putting such checks into check-only mode turns "check
passed" into a **false promise**, which is worse than not checking at all—without a check, nobody
believes they are protected.

* Device quota: queries the cluster, where another user can consume the quota between check and
  launch;
* Registry reachability and free disk space: the exact same problem.

Therefore, **check-only mode may contain only checks whose answers cannot change between check
time and launch time**. That rule directly settles the boundary:

| Category | Put in check-only? | Why |
|---|---|---|
| Pure arithmetic (total leases, wall-clock headroom) | **Yes** | Computed from configuration + task package alone without acquiring resources; the answer cannot change |
| Configuration properties (whether images are pinned by digest, whether requested resources fit within the selected profile's **declared** capabilities) | **Yes** | Config-against-config, zero network calls |
| External state (quotas, whether an image can be pulled, free disk space) | **No** | Answers expire; belongs to named runtime outcomes such as placement (`placement_timeout`) |

## 4. Corollary: `required == wall_s` Is Not "Just Enough"

`required` is a model-computed **estimate**; wall-clock limit is a **hard ceiling**. When the two
are equal, the check is effectively asserting "my model has zero error"—any variance will breach
the ceiling. Headroom is therefore not optional insurance; it is **acknowledging that `required`
is an estimate**. It must live in production code, have a name, and be configurable. Headroom that
exists only in a test is no headroom at all—the exact same defect as "a test pinning a quantity
that production code ought to derive" (see total lease count in Section 1).

## 5. How All Three Map onto Ownership

See [CONTROLLER_TAKEOVER.md](CONTROLLER_TAKEOVER.md):

* First kind: `_owner_lock` previously had no upper bound (fixed: bounded, configurable, and
  records timeout evidence);
* Second kind: `owner_verdict` treated PID existence as liveness (fixed: PID existence is
  necessary but not sufficient; expired heartbeat + live process → reject by default, allow
  takeover with `force`);
* Third kind: the ownership layer deliberately performs **no** checks whose answers can go
  stale—verdicts read exclusively on-disk records and local `/proc`, querying no external system.
