## Summary

Prompt cache signatures fail closed for opaque, unstable, recursive and oversized inputs instead of producing keys that can collide or never terminate. Exact built-in types are preserved, so values such as `1`/`True`, `1`/`1.0` and `[1, 2]`/`(1, 2)` no longer share a key.

## Implementation

- Shared bounded canonicalizer (`to_hashable`):
  - accepts exact `int`, `float`, `str`, `bool`, `bytes`, `None`, `dict`, `list`, `tuple`, `set`, `frozenset`, plus exact NumPy bool/int/float scalars (keyed by their NumPy type with the exact built-in value from `item()`);
  - rejects primitive subclasses and other objects (`Unhashable`, a cache miss), so overridden `__eq__`/`__hash__` cannot make different values match;
  - limits each value to 10 000 containers and depth 32; repeated references are charged their full logical size and height, so hashing, comparison and provider serialization stay within the same bound;
  - `IS_CHANGED`/`fingerprint_inputs` values use a smaller limit (64 containers, depth 8, counted on the per-batch result list).
- Strict graph-link predicate shared by validation, execution and caching: a plain two-item list with a `str` node id and a non-negative plain `int` slot index.
- Node expansions are checked before their nodes are added: a link-shaped value that `is_link` rejects (negative, `bool` or float slot, list/str subclass) raises an error instead of being passed to the node as a literal list.
- Signature construction:
  - each node's inputs are canonicalized once per `add_keys` call and shared by every key that includes the node;
  - each node's inputs are snapshotted before its `is_changed` value is awaited and compared again after all awaits; a node whose inputs changed, and every node that depends on it, fails closed;
  - keys and their per-node fragments cache their hash, so cache lookups and `clean_unused` do not walk the key structure again. They compare and serialize exactly like plain tuples.

## Compatibility

- Signature format changes, so external cache provider digests change once; existing external entries are not reused after the upgrade, and mixed-version deployments do not share entries.
- `["id", -1]`, `["id", True]`, `["id", 0.0]` and list/str-subclass links are rejected: by validation (`bad_linked_input`) for submitted prompts, and with an execution error for node expansions.
- Inputs or fingerprints that contain primitive subclasses, `OrderedDict`/`defaultdict`/namedtuples, `bytearray`, non-primitive dict keys or values beyond the limits are no longer cached. JSON prompts cannot contain these values.
- `to_hashable` returns nested tuples instead of frozensets. `get_immediate_node_signature` returns `[nan]` whenever the node cannot be keyed.

## Conflict reconciliation

Rebased onto current `master`, including the per-prompt cache binding from Multiple Concurrent Workflows. All canonicalizer and signature state is local to one `add_keys` call.

## Review follow-up

- Repeated references can no longer pass the work limit while expanding exponentially in later hashing and comparison.
- Key hashes are cached; per-node inputs are no longer canonicalized again for each descendant.
- Malformed links in node expansions are reported instead of being reinterpreted as values.
- NumPy scalar fingerprints and inputs are keyed again, through an explicit type list.

## Validation

- `pytest tests-unit/execution_test`: 305 passed (`master`: 227).
- `pytest tests/execution --skip-timing-checks` (CPU): 351 passed, 7 skipped, the same as `master`.
- `ruff check` on the changed files: passed.
- 300-node chain, CPU, stubbed torch: key construction with scalar inputs 1.25 s → 0.11 s and with 200-element list inputs 3.8 s → 0.19 s versus `master`. Hashing all 300 keys again takes 0.02 ms (`master`: 0.004 ms; previous revision of this PR: 299 ms with list inputs).

## Scope

- `comfy_execution/caching.py`
- `comfy_execution/graph_utils.py`
- `execution.py`
- `tests-unit/execution_test/test_caching.py`
- `tests-unit/execution_test/test_graph_utils.py`
- `tests-unit/execution_test/test_link_validation.py`
