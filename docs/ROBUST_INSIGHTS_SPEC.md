# Robust compiler insights

Hardware tables record immutable facts about a target. A search result depends
on the workload, candidate pool and available evidence. For example, a cache
policy that wins at batch 64 can lose at batch 1. A separate
`RobustInsightBank` lets the compiler reuse that observation and recheck its
conditions at each decision without changing hardware facts.

`selkie.insights_contracts` defines **`selkie.insights.v1`** in Layer 1.
The module uses only the Python standard library. Its frozen records and
tuple-valued collections require no device, probing or executable rule text.

## Planned workflow for v0.5.0 → v0.6.0

1. **Local calibration** with `selkie compile --calibrate` (`<= 1 min`)
   starts with legal candidates and the canonical plan `rho_0`. Match the
   motif, rank the pool, evaluate dominance against current telemetry and
   apply the caller's robustness budgets. Measure promising survivors
   against the baseline and record the context and evidence.
2. **Offline distillation** with `selkie distill` (`<= 1 hr`) aggregates
   evidence across workloads, tests proposed rules on stress slices and
   emits a versioned bank for subsequent compilations. Refresh the bank
   independently of the hardware tables.

These times are planning targets. The contract implements selection and
serialization. The compiler remains responsible for legality, measurement,
promotion and runtime rollback.

## Records and selection

Every identifier, candidate, motif, field key and slice name is a non-empty
string with no surrounding whitespace. Every record carries a
`provenance_digest` of exactly 64 lowercase hexadecimal digits, optionally
prefixed by `sha256:`, identifying the supporting evidence. Numeric fields
accept finite integers or floats. Booleans and numbers are distinct.

All three selection methods preserve the first occurrence of each input
candidate and append `canonical_rho0` if absent. Only ranking changes the
relative order of survivors. Even an empty pool returns the baseline.

### CandidateOrderPrior

- `prior_id` identifies a ranking for an exact `motif_key`.
  `ranked_candidates` is non-empty and contains unique names.
- `non_binding` and `always_retain_canonical_rho0` both default to and
  require `true`. `expected_gain_ratio` defaults to 1.0 and must exceed zero.
- `evaluate_priors` visits matching rankings by descending gain, breaking
  ties by ascending ID. Emit each listed candidate already in the pool once,
  then emit the remaining candidates in input order. A ranking cannot
  introduce an unavailable optimization or remove a search alternative.

### PredicatedDominancePruner

- `pruner_id` identifies a rule with distinct `dominated_candidate` and
  `dominating_candidate`, a `predicate` and a strictly positive
  `margin_delta`. `fail_open_on_unknown` defaults to and requires `true`.
- `evaluate_pruners` builds directed edges from dominated candidates to
  witnesses only for true predicates with both endpoints in the supplied
  pool. Ignore edges targeting the baseline for removal. An omitted
  baseline cannot serve as a witness in that call.
- Follow witness chains independently of rule order. Retain every member
  of a cycle with no path out of its strongly connected component.
  An outside witness permits pruning the cycle. For example, with
  `a → b → a` and `d → a`, keep both `a` and `b` and drop `d`.
  Adding `b → e` with an available, undominated `e` leaves `e` and the baseline.

### MinimaxRegretCertificate

- `cert_id` identifies bounds for a `candidate` under an
  `uncertainty_set_id`. `stress_slices` is a non-empty sequence of unique
  names. `max_latency_regret` and `max_kl_mbpb` (KL divergence in millibits
  per byte) are non-negative.
- `downside_class` is either `structural_hard` or `distribution_bounded`.
  The boolean `requires_lcb_rollback` must be true for distribution-bounded
  evidence, so the runtime can roll back on a lower confidence bound.
  Structural bounds allow either value. `online_escape_mode` is null or a
  non-empty stripped string.
- `filter_by_robustness_budget` accepts finite non-negative `max_regret` and
  `max_kl_mbpb`. Drop a non-baseline candidate if **any** of its certificates
  exceeds either limit. Equality passes. Uncertified candidates remain
  available for measurement.

## Predicate language

A comparison has exactly `op`, `left` and `right`. Operands are JSON
booleans, integers, finite floats, strings, arrays of these scalars for
membership, or field references. `{"field":"r_intra"}` reads a context key.
`{"field":"mall_bytes","scale":0.8}` multiplies a numeric reading by a
finite numeric scale. Arrays become tuples in memory.

Ordering (`<=`, `<`, `>=`, `>`) requires two numbers. Equality (`==`)
compares two numbers, two strings or two booleans. Membership (`in`) takes
the three-valued OR of scalar equalities against a tuple. Missing keys,
nulls, non-finite readings, overflow and incompatible comparisons yield
unknown. A shifted workload can also make a previously true guard false.

| JSON node | True | False | Unknown |
| --- | --- | --- | --- |
| `{"op":"and","terms":[…]}` | All true | Any false | Otherwise |
| `{"op":"or","terms":[…]}` | Any true | All false | Otherwise |
| `{"op":"not","term":…}` | Child false | Child true | Child unknown |

Both term arrays must be non-empty. `evaluate_three_valued` represents
unknown as Python `None`. Only the outermost `evaluate` converts unknown
to false. In particular, negating a missing reading cannot activate pruning.

## Wire format and identity

The empty bank in canonical form is

```json
{"certificates":[],"priors":[],"pruners":[],"schema":"selkie.insights.v1"}
```

All listed fields are required on the wire, including constructor defaults
and nullable fields. Reject extra or missing keys, duplicate object keys,
wrong types, unsupported operators, non-finite numbers and other schemas.
IDs are unique within each array. Sort arrays by `cert_id`, `prior_id` and
`pruner_id` respectively. Preserve ranking, slice and predicate term order.
Encode with Python `json.dumps` using `sort_keys=True`, `separators=(",", ":")`,
`ensure_ascii=True` and `allow_nan=False`. The bank digest is lowercase
SHA-256 hex over the UTF-8 bytes of that exact text with no trailing newline.

## Illustrative seed

The round-trip test uses the following examples. The numbers illustrate
the contract and carry no hardware performance guarantee.

| ID | Entry | Effect |
| --- | --- | --- |
| `absorb` | MLA prior, gain 1.2 | Try `weight_absorption` before `explicit_kv` for `mla`. |
| `cdna3_cache` | CDNA3 pruner, margin 0.05 | Prefer `cached` over `stream_nt` when `r_intra >= 2` and `working_set_bytes <= 0.8 * mall_bytes`. |
| `branchless` | Dequantization prior, gain 1.0 | Once the compiler proves finite endpoints, match `proven_finite_dequant` and try `branchless` before `checked`. |
| `fp8_bounds` | FP8 min-max certificate | For `fp8_minmax` under `activation_shift`, bound regret at 0.03 and KL at 0.2 mBPB across `outliers` and `long_context`. Use `distribution_bounded`, require LCB rollback and allow online escape `K=0`. |

For the CDNA3 example, the caller selects the target-specific bank. At
`B=64`, reuse 2 and a working set of 80 out of 100 bytes satisfy the guard.
At `B=1` with reuse 1, at 81 bytes, or without a cache capacity reading,
`stream_nt` stays in the pool.
