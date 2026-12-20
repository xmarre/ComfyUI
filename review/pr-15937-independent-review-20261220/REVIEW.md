# Independent hostile review — PR #15937 (fail-closed prompt cache signatures)

Reviewed revision: `72f0ca6dfa1bea152e8e599d781311cbf47d0ead` ("Harden prompt cache signature
canonicalization", 1 commit, 6 files, +1068/-43).
Recorded PR base: `8ad078bbf81b966cc3c1e96ad9d2d13293f91347` (also the real merge-base).
Upstream master at review time: `3c786618c44d24ee483cc5a5ca9f943e10a8ee3a` (PR is 1 ahead, 633 behind).
Head branch: `xmarre/ComfyUI:pr-12936-cache-signature-hardening`. GitHub state: OPEN, mergeable=true,
mergeable_state="behind". No public review comments were posted and the PR was not modified.

Review mirror (this branch): `xmarre/ComfyUI:pr-15937-independent-review-20261220-mirror`.

## 1. Topology and safety

* `git merge-base origin/master <head>` = `8ad078bb…` — the base claimed by the PR body is exact.
* Files changed upstream since base: `comfy_execution/caching.py` 1 commit (`17fc6fe5`
  "Multiple Concurrent Workflows - Part 1", rewrites `BasicCache` to bind prompts through the
  `current_prompt_id` contextvar), `execution.py` 13 commits (concurrent workflows, lazy/dynamic
  input validation, `--force-output-rerun`, assets default-on). The other four files are new in
  this PR (`test_caching.py`, `test_graph_utils.py`, `test_link_validation.py` do not exist at base).
* `git merge-tree --write-tree origin/master <head>` produced tree `2420dcf0…` with no conflicts, and
  the synthetic merge commit `50ffa66c…` was materialized in a throwaway worktree for testing. The PR
  therefore still applies cleanly to today's master despite being 633 commits behind.
* Worktrees used (all detached, none touch the PR branch or master): base `8ad078bb`, head
  `72f0ca6d`, merged `50ffa66c`, master control `3c786618`.

## 2. Architecture summary

Signature construction runs once per prompt inside `CacheKeySet.add_keys` (called from
`BasicCache.set_prompt`). For every node, `get_node_signature` walks the ancestor chain and builds one
nested key; keys index the output cache and are also handed to external cache providers
(`comfy_execution/cache_provider.py`) which store `sha256(json(canonical(key)))`.

Base (`8ad078bb`) canonicalized values with a recursive `to_hashable` that accepted any
`int/float/str/bool/bytes/None`, any `Mapping` and any `Sequence`, and returned an opaque
`Unhashable()` for everything else. The PR replaces it with an exact-built-in canonicalizer:

* `_canonicalize_signature_impl` — exact primitive/container types only, per-value budget of 10 000
  container visits and depth 32, cycle detection through an `id()` active set, a per-call `id()` memo,
  pre-descent `list(obj.items())`/`list(obj)` snapshots, type-tagged `(tag, module, qualname, value)`
  payloads, dual value/sort representations, and fail-closed returns for budget/depth/cycle/ordering
  ambiguity. `to_hashable` returns only the value half, or a fresh `Unhashable()` on failure.
* `_shallow_is_changed_signature` — same canonicalizer with a deliberately smaller budget (64 visits,
  depth 8) applied to the list that `IsChangedCache.get` returns.
* `_snapshot_input_items` — canonical snapshot of one node's input mapping; links are encoded as
  `("link", node_id, index)`, everything else as a canonical value; any non-`str` key or any fail-closed
  value aborts the whole node.
* `get_node_signature` — walks ancestry once with snapshots, then re-canonicalizes the live input
  mapping after each awaited `is_changed_cache.get()` and fails closed on drift; a fail-closed fragment
  propagates to the whole node key instead of being embedded in a reusable key.
* `_walk_ordered_ancestry` — one walker for both the legacy public contract (returns `(ancestors,
  order_mapping)`) and the snapshot-aware variant.
* `graph_utils.is_link` — now requires a plain `list`, a plain `str` node id and a non-negative plain
  `int` index; `execution.validate_inputs` uses the same predicate.

## 3. Confirmed findings

### F1 (P2) IS_CHANGED payloads that base could canonicalize are now permanently uncached
* File/lines: `comfy_execution/caching.py:224-240` (`_shallow_is_changed_signature`), reached from
  `_get_immediate_node_signature` at `comfy_execution/caching.py:350`.
* Invariant: a node whose inputs and IS_CHANGED value are unchanged between runs must reuse its cached
  output. `IsChangedCache.get` returns whatever `IS_CHANGED`/`fingerprint_inputs` produced, wrapped in a
  list (`execution.py:98-105`), and the API types that return value as `Any`.
* Trigger: any IS_CHANGED payload outside exact built-ins within 64 container visits and 8 depth levels.
  Measured cliffs (probe4/probe7): numpy scalars (`numpy.float64`, i.e. any `float`/`int` subclass — base
  accepted these because the old check was `isinstance`), >=64 nested containers in one batch list
  (`tuples_63` keyed, `tuples_64` fail-closed), nesting depth >=8 (levels 1-7 keyed, 8+ fail-closed).
* Observed vs expected: PR returns `Unhashable()` → the node key is a fresh identity sentinel each run →
  no reuse. Base produced a stable key and reused the cached output.
* Why this PR exposes it: the budget was introduced here; the IS_CHANGED channel is narrower than the
  input channel (64/8 vs 10 000/32) even though IS_CHANGED values are arbitrary user code results.
* Impact: fail-closed propagates through ancestry, so one such node disables caching for its whole
  downstream chain on every run — re-execution cost, not wrong output. Stock ComfyUI nodes are unaffected
  (all built-in `IS_CHANGED`/`fingerprint_inputs` return `str`, `float("nan")`, `None`, `int` or mtime
  floats; checked in `nodes.py:589,1809`, `comfy_extras/nodes_audio.py:424`, `nodes_painter.py:107`,
  `nodes_video.py:381`, `nodes_model_state.py:25` + `comfy/model_state.py:173`). Exposure is custom nodes.
* Recommended correction (not implemented): accept primitive subclasses in the IS_CHANGED channel, or
  give it the general budget; document that an out-of-budget fingerprint disables caching downstream.

### F2 (P3) Node input values outside exact built-ins lose cacheability
Same mechanism on the input channel (`comfy_execution/caching.py:80-204`). probe1 measured base-keyed to
PR-fail-closed for: `dict` with tuple keys, `OrderedDict`, `defaultdict`, `namedtuple`, `bytearray`, and
input nesting deeper than 32 levels (probe6b/probe7 depth cliff; the container-visit cliff is >10 000
containers per value — keyed at 9 999, fail-closed at 10 000). JSON-decoded prompts cannot produce these,
so exposure is Python-side prompt construction/override and non-JSON API clients. Direction is safe
(no false reuse); cost is cache misses. PR body states this boundary is intentional; the review point is
that the affected set is larger than "opaque objects" — it includes containers and scalars that base
hashed successfully.

### F3 (P3) Strict `is_link` changes accepted prompts
* File/lines: `comfy_execution/graph_utils.py:1-13`, `execution.py:917-921`.
* Measured with the real `validate_inputs` in both trees (probe5):

| input value | base 8ad078bb | PR 72f0ca6d |
|---|---|---|
| `["1", 0]` | valid | valid (unchanged) |
| `["1", -1]` | **valid** — executed with last-output semantics (`RETURN_TYPES[-1]`) | `bad_linked_input` |
| `["1", 0.0]` | escaped as `TypeError`, surfaced by `validate_prompt` as `exception_during_validation` | `bad_linked_input` |
| `["1", True]` | escaped as `IndexError` → `exception_during_validation` | `bad_linked_input` |
| `LinkList(["1",0])` (list subclass) | valid | `bad_linked_input` |
| `[NodeId("1"), 0]` (str subclass id) | valid | `bad_linked_input` |
| length-1 / length-3 lists | `bad_linked_input` | `bad_linked_input` |
| `[3, 5]`, `["a", "b"]` (non-link 2-element widget-like lists) | escaped as `KeyError` → `exception_during_validation` | `bad_linked_input` |

* Net: three previously-crashing shapes become clean validation errors (improvement); negative indices,
  bool indices and `str`/`list` subclasses were previously accepted and are now rejected. Frontend JSON
  emits plain non-negative ints, so real-world exposure is third-party API clients that serialize
  integers as floats/negatives and Python-side prompt builders using list or str subclasses.
* Recommended correction: none required; call out the negative-index rejection in the PR description as
  an intentional contract tightening (it currently reads as pure hardening).

### F4 (P3) Cache-key format change invalidates external provider keys and grows key size
`cache_provider._serialize_cache_key` digests the canonical form, so every stored external entry becomes
unreachable on upgrade. probe8: same node inputs → base digest `8d499e8f…`, PR digest `eec7db40…`; both
stable across `PYTHONHASHSEED=0/1/12345` (probe7/probe8), so the change is a one-time invalidation rather
than instability. Mixed-version fleets sharing one provider store will never share keys. Key payload also
grows: measured `len(repr(key))` 96 → 361 for a representative small input set (probe2). No version tag,
dual-read window or migration note exists in the PR.

### F5 (P3) Signature CPU shifts by input shape
probe2/probe3 (CPU-only, torch stubbed out, min of 3 samples):

| graph | payload | base | PR | ratio |
|---|---|---:|---:|---:|
| 120-node chain | 50-element int list per node | 353 ms | 369 ms | 1.05x |
| 120-node chain | 400-char string only | 181 ms | 101 ms | 0.56x |
| 120-node chain | small dict | 274 ms | 162 ms | 0.59x |
| 150-node chain | 200-element int list | 728 ms | 1961 ms | 2.70x |
| 400-node chain | 200-element int list | 6063 ms | 14370 ms | 2.37x |
| 400-node chain | 4 dicts x 50 floats | 7615 ms | 19284 ms | 2.53x |

Cause is measurable, not speculative: probe3 counted outermost `to_hashable` calls during one `add_keys`
pass — base 120 (one per node signature), PR 36 300 (snapshot pass plus live re-canonicalization pass for
every input of every ancestor of every node). Single-value cost also rises (`to_hashable` over 20 000
floats: 4.03 ms → 10.70 ms) because each primitive becomes a tagged tuple and floats additionally get a
`repr()` sort key. The O(ancestors^2) traversal itself is pre-existing in both revisions. Absolute numbers
here are synthetic (every node carries the same container payload); graphs dominated by scalars and strings
are faster than base, so this is a shape-dependent risk rather than a uniform regression.

## 4. Rejected hypotheses (decisive contrary evidence)

1. "The live re-snapshot false-fails-closed for v3 nodes because dynamic-input finalization mutates
   `node["inputs"]`." Rejected: `comfy_api/latest/_io.py` reads `live_inputs` only (`get_finalized_class_inputs`
   copies the class dict at line 2037; every other reference is a read). probe10 with the real
   `DynamicPrompt` + real `IsChangedCache` shows nodes 1-2 keys equal across prompt rebuilds in both
   revisions.
2. "Strict `is_link` breaks list-valued widget inputs." Rejected: on base such inputs already failed —
   `bad_linked_input` for length != 2, escaping `KeyError` for length 2 (probe5). The PR changes the error
   class, not the acceptance set, for that shape.
3. "New `.get()` guard against a missing ancestor changes behavior." Rejected: for a dangling link base
   produced a NaN-tainted unstable key (`[nan]` from the public helper embedded by `to_hashable`) and PR
   produces `Unhashable` — both non-reusable, neither raises (probe11).
4. "External cache providers break on the new key shape." Rejected against current master's provider:
   nested tuples/strings canonicalize fine; `Unhashable()` keys give `_contains_self_unequal=True` and
   digest `None`; NaN-bearing keys are flagged as well (probe4). Keeping `Unhashable.value = float("nan")`
   is load-bearing and correct.
5. "Recursion/depth handling regressed." Rejected: a self-referential list raised `RecursionError` on base
   and fails closed on the PR (probe1) — the base comment claiming frozensets/tuples cannot recurse
   infinitely was false for lists.
6. "Type-tagged keys lose distinctions." Opposite: base conflated `{k: 1}` with `{k: True}`, `[1,2]` with
   `(1,2)` and `1.0` with `1` (false cache hits); the PR separates them (probe1).
7. "Set ordering makes keys process-dependent." Base could not canonicalize sets at all; PR keys are stable
   across hash seeds (probe7/probe8).
8. "The ancestry walker changed traversal semantics." Rejected: `get_ordered_ancestry` returns identical
   ancestor order and mapping for chain, diamond, multi-output links, shared-ancestor-two-paths,
   reverse-key-order and self-loop graphs (probe6a).
9. "Huge integers break the sort key." Rejected: with `sys.get_int_max_str_digits()=4300`, `10**5000` as a
   value, as a dict key and among mixed keys stays keyed in both revisions (probe6c) — the raw-int sort key
   is what makes this work.
10. "The snapshot guard detects whole-node replacement." Not supported: `_get_immediate_node_signature`
    captures `node = dynprompt.get_node(node_id)` before the await, and `DynamicPrompt.override_node`
    installs a *new* dict, so replacement stays invisible (in-place input mutation is visible because
    `get_node` returns live dicts). Base had the same staleness, so this is not a regression — it only
    bounds what the guard actually covers. Executed confirmation (probe12): replacing node 2 through
    `override_node` during the awaited IS_CHANGED phase — the pattern `comfy_extras/nodes_loop.py:231`
    uses at runtime — left both revisions holding the pre-swap key (`kind=frozenset` on base,
    `kind=tuple` on the PR, neither equal to the post-swap key, neither fail-closed). The guard therefore
    covers in-place input mutation only.

## 5. Tests executed

Environment: Windows, Python 3.12.0, torch 2.7.1+cpu (CPU forced via `-p cpufix` / `args.cpu = True`),
pytest 9.0.2, ruff 0.17.8. Third-party packages were installed into out-of-tree `--target` directories
(`comfy-aimdo`, `comfy-kitchen`, `huggingface-hub<1`, `av>=17`, `blake3`, test requirements) so the global
environment and the user's checkout were untouched.

| check | command (run from the named tree) | result |
|---|---|---|
| PR unit tests at head | `pytest tests-unit/execution_test -q -p cpufix` @ `72f0ca6d` | 211 passed |
| base control | same @ `8ad078bb` | 167 passed (+44 = PR new tests) |
| PR on today's master | same @ merged worktree `50ffa66c` | 271 passed, 0 failed |
| master control | same @ `3c786618` | 227 passed |
| async-plugin artifact | before installing `pytest-asyncio`, both merged and master showed the identical 36 failures (`async def functions are not natively supported`); comparison of the two FAILED sets was empty | failures environmental, not PR-caused |
| lint | `ruff check <6 changed files>` with repo `pyproject.toml` config | All checks passed |
| line endings | blob-level CR scan of all six files at head (probe9) | 0 CR bytes (CI CRLF gate satisfied) |
| full `tests-unit` suite | `pytest tests-unit -q -p cpufix` @ merged and @ master | both aborted after `model_management` init with no summary line; identical behaviour, so inconclusive locally and not PR-attributable |

Probes (this directory, run against the extracted revision copies in `revisions/`): probe1 value-parity
corpus, probe2/probe3 CPU + call counts, probe4 provider digests + IS_CHANGED boundaries, probe5 real
`validate_inputs` matrix in both trees, probe6 ancestry parity + budget cliffs + big ints, probe7 depth
cliffs + cross-seed determinism, probe8 provider digests across hash seeds, probe9 blob line endings,
probe10 end-to-end key stability with real `DynamicPrompt`/`IsChangedCache`, probe11 dangling link and
`NOT_IDEMPOTENT` parity, probe12 whole-node replacement during the awaited IS_CHANGED phase in both trees.
Probe scripts hardcode `ROOT = D:\AI Code\comfyui\review-probes`; edit `ROOT` to
re-run from another checkout, and keep the `base/`, `pr/`, `master/` extracts beside it (mirrored here under
`revisions/`).

## 6. CI assessment

Checks present on head `72f0ca6d`: `cla-assistant` (success), `Socket Security: Pull Request Alerts`
(success), `Socket Security: Project Report` (success). Total 3, all third-party/non-Actions. No
GitHub Actions jobs exist for this head: `.github/workflows/test-unit.yml` triggers on `pull_request` and
`pullrequest-ci-run.yml` only runs the GPU matrix when a maintainer adds the `Run-CI-Test` label, so a fork
PR without approval gets no unit-test, execution, launch, build or ruff coverage. Consequence: upstream CI
provides zero validation for this head; the local results in section 5 are currently the only execution evidence.

## 7. Regression and compatibility assessment

* Correctness direction is conservative throughout: every newly rejected value produces a fresh
  `Unhashable()` identity key, so the failure mode is cache miss, never stale reuse. No probe produced a
  false cache hit that base avoided.
* Stock ComfyUI prompts (JSON-decoded inputs, built-in IS_CHANGED values) keep their behavior: keys equal
  across rebuilds, sensitive to value and link changes, NaN fingerprints still non-reusable (probe10).
* Current upstream interaction is benign in the tested configuration: with #17488 per-prompt cache
  binding the key set remains a per-prompt object, all canonicalizer state is call-local (`active`, `memo`,
  `budget`), and the merged tree passes the full execution test suite. The PR reentrancy exposure is
  unchanged from base.
* Ecosystem compatibility notes: `to_hashable` keeps its name but changes return shape (frozensets → nested
  tuples) and gains optional keyword arguments — positional single-argument callers still work, anyone
  introspecting the old structure or hashing it themselves does not. External provider keys change digest
  (F4). Prompt producers relying on negative slot indices or `str`/`list` subclasses are rejected (F3).
* Merge-readiness risk is dominated by staleness rather than conflict: 633 commits behind, with the two
  most-touched files (`caching.py`, `execution.py`) actively changing upstream. Clean application was
  verified today but must be re-verified at merge time.

## 8. Merge-readiness verdict

**Mergeable with reservations.** No P0/P1 defect was found: the canonicalizer is conservative, the legacy
public helper shapes are preserved, ancestry traversal is bit-identical, provider integration works against
current master, ruff and the CRLF gate pass, and the suite passes both on its own base and merged onto
today's master. Before merge I would want: (a) a decision on F1 — widen the IS_CHANGED channel or accept
that numpy-scalar and deeply structured fingerprints disable caching downstream; (b) an upstream CI run
(`Run-CI-Test` / Actions approval) because none exists for this head; (c) a refreshed rebase plus
re-validation, since 633 commits have landed in the two hot files.

## 9. Remaining validation gaps

* No upstream CI evidence for this head (section 6).
* No GPU/real-model execution run; all measurements were CPU-only with stubbed torch where noted.
* `tests-unit` full-suite comparison could not complete locally (section 5); cross-suite effects outside
  `execution_test` are unverified locally and unverified in CI.
* The PR own tests assert the canonicalizer own output tuples (a `_primitive()` helper mirrors the
  implementation) rather than base-vs-PR equivalence, so they cannot detect F1/F2: nothing pins that a
  numpy-scalar IS_CHANGED or an `OrderedDict` input stays reusable. No test covers the 64/8 IS_CHANGED
  budget, provider key-digest change, or >32-level inputs.
* Ecosystem callers of `to_hashable` and of external cache providers were not enumerated (out of repo scope).
* The stale-`node` blind spot for `override_node` during the awaited IS_CHANGED phase (rejected hypothesis
  10) is exercised by upstream (`comfy_extras/nodes_loop.py:231`) and reproduced by probe12, but has no
  repository test and no PR coverage; whether a loop-close replacement can land inside an in-flight
  signature pass under #17488 concurrent workflows was not established empirically.

## 10. Artifacts

* Mirror branch: `xmarre/ComfyUI:pr-15937-independent-review-20261220-mirror` (created from PR head, never
  rebased onto other mirrors; existing `pr-15937-*-mirror` branches untouched).
* Checkpoint commits: initial push at `72f0ca6d` (PR head pointer), then this report plus probes.
* Nothing was pushed to `Comfy-Org/ComfyUI`; no PR files, `master`, checkpoints or companion branches changed.

## 11. Telemetry and self-assessment

Harness token telemetry is not exposed to the tools available here, so usage is reported as wall-clock and
command counts: 40+ shell commands, three worktrees plus one synthetic merge commit, eleven probe scripts,
four full pytest suite runs (211 / 167 / 271 / 227 tests), two timing campaigns (about 3.5 min total, dominated
by the O(ancestors^2) base/PR signature loops), and six out-of-tree wheel installs.

Provisional self-assessment (subject to external audit): technical correctness 22/25 (findings are measured,
but F1 real-world frequency depends on custom-node behaviour that was not surveyed across the ecosystem);
evidence and reproducibility 19/20 (every claim has a probe or a test run; full-suite comparison stayed
inconclusive locally); architectural comprehension 14/15 (provider, IS_CHANGED and concurrent-workflow paths
traced to source); regression analysis 14/15 (base-vs-head-vs-master all measured; ecosystem callers not
enumerated); repository safety 15/15 (PR untouched, unique mirror, detached worktrees, no upstream pushes);
execution efficiency 8/10 (the timing campaigns were long and one probe payload shape had to be re-run
after a JSON-round-trip artifact). Provisional total **92/100**.
