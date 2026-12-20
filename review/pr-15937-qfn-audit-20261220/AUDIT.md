# Independent audit of the QFN review of Comfy-Org/ComfyUI PR 15937

Reviewed: PR head `72f0ca6d` (1 commit on base `8ad078bb`, 1 ahead / 633 behind master `3c786618`),
QFN mirror `pr-15937-independent-review-20261220-mirror` at `193cd71a`.
Evidence: probes in this directory, outputs in `results.txt`. Torch is stubbed; no GPU or full-suite run.

## Verdicts on QFN findings

| QFN item | Verdict | Evidence |
|---|---|---|
| F1 IS_CHANGED channel narrowing | Confirmed. Correction proposal unsafe as worded. | `p_boundaries`: base keys `np.float64`, `str` subclass, 64 tuples, depth 9; PR misses all. `p_subclass_eq`: base gives a false hit for a `str` subclass with permissive `__eq__`; PR fails closed. "Accept primitive subclasses" reintroduces that stale-reuse path. Safe form: normalize to the exact built-in through unbound built-in methods (`float.__float__`, `str.__str__`, ...). `np.int64` is not an `int` subclass, so the proposal would not cover it; base missed it too. Cliff numbers count the raw `get()` value; `IsChangedCache` wraps fingerprints in a list, so a fingerprint's own budget is one container and one level lower. |
| F2 input channel narrowing | Confirmed. One boundary misstated. | `OrderedDict`, `defaultdict`, namedtuple, `bytearray`, tuple-key dict, `np.float64`, `str` subclass, 32-level nesting: keyed on base, missed on PR. `p_budget`: 10 000 containers keyed, 10 001 fail (QFN: "closed at 10 000"). Reachable from Python-built graphs, including stock loop expansion (`LoopIteration.list_item` carries runtime values). |
| F3 strict `is_link` | Confirmed for validated prompts. Incomplete. | `p_islink` truth table matches. Not covered: expansion graphs are not validated (`execution.py` adds ephemeral nodes without `validate_inputs`), so a negative, `bool` or float index, or a subclass link, becomes a literal list input instead of a dependency (`get_input_data`, `graph.py` link scan). Source-traced, not executed end to end. |
| F4 provider digest change | Confirmed. Size figure is input-specific. | `p_provider`: master `1d7b7768…` vs merged `a8c3222f…`, stable over seeds 0/1/999. repr 390 -> 419 for this input; QFN's 96 -> 361 is not a general ratio. NaN and opaque keys: self-unequal, digest `None` in both. |
| F5 perf shift | Trend reproduced. Attribution unsound. Cost understated. | `p_perf`: scalar chains faster (n=300: 1927 -> 515 ms), list200 chains slower (n=300: 4249 -> 11414 ms). Counting outermost `to_hashable` calls (120 vs 36 300) does not measure work, because the single base call recurses over the same O(n^2) data. Missed: frozenset keys cache their hash; PR tuple keys rehash on every lookup and `_clean_cache` pass (n=300 list200, steady state: 299 ms vs 0.004 ms per full pass; see the correction in `results.txt`). |
| H1–H9 | Agreed. | H5, H6, H7 reproduced by `p_boundaries` (base RecursionError, base 1/True, [1,2]/(1,2) and 1/1.0 collisions, base set miss). Others agree with source reading. |
| H10 `override_node` | Agreed: gap predates the PR. | Source: key built at `set_prompt`, override applied later during `StartLoop.execute`. |

## Defects QFN missed

1. Shared-reference inputs bypass the work budget (P3, predates the PR, invalidates the PR's bounded-work claim).
   The `id()` memo charges a shared container once, but the output is a DAG of tuples. `hash`, `==` and the provider's
   recursive walks expand it, at 2^depth per call (`p_alias`: d=22 -> 110 ms per hash; depth 31 is allowed).
   Base pays the exponential cost once at construction; the PR pays it on every lookup. Only Python-built inputs can alias.
2. Per-lookup key rehashing (P3 perf). See F5.
3. Unvalidated expansion path under strict `is_link` (P3 compat). See F3.
4. `get_immediate_node_signature` (public) now returns `[nan]` for any fail-closed input, not only for a missing node,
   and returns tagged values. No in-tree callers.

## Merge readiness

No stale-reuse defect found. The PR removes real base false hits (type conflation, subclass `__eq__`).
Ready after: rebase onto master and an upstream CI run; a decision on F1 using exact-type normalization;
PR-description notes for strict links (including expansion graphs) and the provider digest change.
