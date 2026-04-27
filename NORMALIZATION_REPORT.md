# Feature Normalization — Technical Report

## 1. Motivation

The feature-extraction pipeline produces **30 model features** per C++ source file (19 static, 11 dynamic). These features differ wildly along three independent axes:

| Axis | Examples |
|---|---|
| **Type** | binary flags, bounded ratios, integer counts, continuous measurements |
| **Scale** | comment ratio in [0, 1], execution time in seconds, memory peak in bytes (10⁰ → 10⁹) |
| **Distribution shape** | uniform, right-skewed, bimodal, mostly-zero |

Most ML algorithms — linear regression, SVMs, k-NN, neural networks, k-means, PCA — rely on a meaningful notion of distance or magnitude across feature dimensions. If one feature is `D5_memory_usage_peak ≈ 10⁶ bytes` and another is `S3_comment_ratio ≈ 0.2`, the first dominates the loss surface by six orders of magnitude. Standardising all features to comparable scale is mandatory; **how** to do it is the question this report answers.

The naive solution — apply `StandardScaler` to everything — is wrong because:

1. It assumes approximately Gaussian features. Many of ours are heavily skewed counts.
2. It is severely affected by outliers, which valgrind-based dynamic features routinely produce.
3. It destroys the interpretability of features that already lie in `[0, 1]` (e.g. `S19_encapsulation_score`).
4. It fails on binary features (it works mathematically but produces non-binary values, which models then treat as continuous).

The plan implemented uses **five buckets**, each receiving a transformation tailored to the statistical character of its features. The remainder of this report defends every choice.

---

## 2. Feature Inventory

After pre-processing, **3 columns are removed** as non-features:
- `file` — row identifier
- `D6_memory_usage_avg` — never computed (always `None`)
- `S_uses_stdin` — control flag for the extractor, not a code-quality signal

The remaining **30 features** enter the normalization pipeline:

**Static (19):** `S2`–`S20`
**Dynamic (11):** `D1`–`D5`, `D7`–`D12`

---

## 3. The Bucketing Strategy

### 3.1 Why a single technique fails

A single transformation cannot simultaneously:
- Preserve the `[0, 1]` interpretability of `S19_encapsulation_score`
- Compress the dynamic range of `D10_function_calls_total` (which spans 10⁰–10⁷)
- Tolerate the occasional 100× outlier in `D5_memory_usage_peak`
- Leave binary `D11_compilation_success` unchanged

These are mutually exclusive requirements, so we partition features by their statistical character and apply a different transform per partition.

### 3.2 The five buckets

| Bucket | Statistical character | Transform | Rationale |
|---|---|---|---|
| **A** | Bounded ratios in `[0, 1]` | identity (passthrough) | Already normalized; further scaling adds noise. |
| **B** | Binary flags `{0, 1}` | identity (cast to int) | Scaling destroys binary semantics. |
| **C** | Small bounded counts (range 0–~15) | MinMax → `[0, 1]` | Range is naturally bounded; log compression is unnecessary. |
| **D** | Heavy-tailed counts (range spans 3+ orders of magnitude) | log1p + StandardScaler | log1p tames the right tail; StandardScaler aligns scales. |
| **E** | Continuous measurements with messy tails (timing, memory) | log1p + RobustScaler | RobustScaler tolerates the inevitable valgrind outliers. |

The next two sections develop the mathematics and then justify each assignment.

---

## 4. Mathematical Foundations

### 4.1 MinMax Scaler

**Definition.** For a feature column `x = (x₁, …, xₙ)`,

  `MinMax(xᵢ) = (xᵢ − min(x)) / (max(x) − min(x))`

**Properties.**
- Output ∈ `[0, 1]` exactly, with `min → 0`, `max → 1`.
- It is an **affine transform**: `f(x) = ax + b` where `a = 1 / (max − min)`, `b = −min · a`.
- **Preserves all pairwise distance ratios up to a constant factor**: `|MinMax(xᵢ) − MinMax(xⱼ)| = |xᵢ − xⱼ| / (max − min)`.
- Preserves Pearson correlation exactly (proven in §7.2).

**Weakness.** A single outlier inflates `max(x)` and crushes the rest of the data into a tiny sub-interval near 0. So MinMax should only be used when the *true* range of the feature is bounded and known.

### 4.2 Standard Scaler

**Definition.** For mean `μ = (1/n) Σ xᵢ` and standard deviation `σ = √((1/n) Σ (xᵢ − μ)²)`,

  `Standard(xᵢ) = (xᵢ − μ) / σ`

**Properties.**
- Output has sample mean 0 and sample standard deviation 1.
- Affine: `f(x) = (x − μ) / σ`.
- Preserves Pearson correlation exactly.
- If the input distribution is approximately Gaussian, the output is approximately N(0, 1) — directly comparable across features.

**Weakness.** `μ` and `σ` are **not robust statistics**. A single value at the 99th percentile that is 100× the median pulls `μ` up and inflates `σ`, compressing the bulk of the data near zero. This is why we *only* apply StandardScaler **after** `log1p` compression and percentile clipping.

### 4.3 Robust Scaler

**Definition.** Let `Q₂ = median(x)` and `IQR = Q₃(x) − Q₁(x)` (interquartile range, the 75th minus 25th percentile).

  `Robust(xᵢ) = (xᵢ − Q₂) / IQR`

**Properties.**
- Output has median 0 and `IQR = 1`. Roughly half the data lies in `[−0.5, 0.5]`.
- Affine.
- **Robust to outliers**: median and IQR depend only on rank, so a single value at 100× the median moves `Q₂` and `IQR` by at most one rank position.

**Why use it instead of StandardScaler.** When clipping outliers is undesirable (e.g. you want to retain the information that *some* programs are catastrophically slow), RobustScaler scales the bulk of the data sensibly while leaving outliers as identifiable extremes. After RobustScaler, an outlier at `5.0` is still an outlier — it doesn't get crushed near 0 or distort the scale of the median rows.

### 4.4 The `log1p` Transform

**Definition.** `log1p(x) = ln(1 + x)`, defined for `x > −1`. For our feature values (counts, times, bytes — all `≥ 0`), it is well-defined everywhere.

**Why `log1p` and not `log`.** Plain `log` is undefined at zero. Counts naturally take the value 0 (e.g. `S16_num_classes` for procedural files). `log1p(0) = 0` solves this cleanly; for `x ≫ 1` we have `log1p(x) ≈ log(x)` so we still get logarithmic compression of the tail.

**Variance-stabilising property (informal).** If `X ~ Poisson(λ)`, then `Var(X) = E[X] = λ`, so the variance grows with the mean — exactly the pattern in `D10_function_calls_total` (programs that call more functions also vary more in their counts). The delta method gives:

  `Var(g(X)) ≈ (g'(E[X]))² · Var(X)`

For `g(x) = log(1 + x)`, `g'(x) = 1 / (1 + x)`, so

  `Var(log1p(X)) ≈ Var(X) / (1 + E[X])² = λ / (1 + λ)² ≈ 1/λ` for large `λ`.

The point is not the asymptotic value but the **shape**: `log1p` *reduces* the variance of large values relative to small ones, equalising spread across the range. This is exactly the heteroscedasticity correction we need before standardising.

**Compression of the right tail.** A 10,000× span in raw values becomes a 10× span after `log1p`:

| `x` | `log1p(x)` |
|---|---|
| 0 | 0.0 |
| 1 | 0.69 |
| 100 | 4.6 |
| 10,000 | 9.2 |
| 1,000,000 | 13.8 |

**Monotonic.** `log1p` is strictly increasing, so it preserves rank order and hence Spearman correlation **exactly** (proven in §7.3).

### 4.5 Percentile Clipping (Winsorization)

**Definition.** For a chosen upper percentile `p` (we use `p = 99`),

  `Clip(xᵢ) = min(xᵢ, Q_p(x))`

where `Q_p(x)` is the `p`-th percentile of the training column.

**Rationale.** Even after `log1p`, a single pathological row (e.g. valgrind on a file that allocates 10⁹ bytes) can still skew the mean and standard deviation enough to distort `StandardScaler`. Clipping at the 99th percentile caps that influence at the 99th-percentile value, leaving 99% of rows untouched.

**Why fit clip thresholds on training data only.** Using percentiles from the test set would leak test information into the transformer; the clipping threshold `Q_p` must be a frozen parameter learned at fit time.

---

## 5. Bucket-by-Bucket Justification

### 5.1 Bucket A — Passthrough (Bounded Ratios) — 5 features

**Members:** `S3_comment_ratio`, `S11_code_duplication`, `S19_encapsulation_score`, `S20_cohesion_score`, `D4_cpu_utilization_percent` (after dividing by 100 and clipping to `[0, 2]`).

**Why no transform.** These features are *constructed* to lie in `[0, 1]`:

- `S3 = comment_lines / nloc` — definitionally in `[0, 1]` for sane inputs.
- `S11` — duplicated_blocks / total_blocks ∈ `[0, 1]`.
- `S19` — (private + protected members) / total members ∈ `[0, 1]`.
- `S20` — TCC = connected_pairs / total_pairs ∈ `[0, 1]`.

Applying any further scaling either:
- **Destroys interpretability**: a `S3 = 0.25` value (one quarter of code is comments) is meaningful in raw form. After StandardScaler it becomes `−0.4` — readable to a model but no longer to a human.
- **Wastes resolution**: `MinMax` on a feature already in `[0, 1]` only stretches it if no row hits 0 or 1, and even then the stretching factor is tiny.

**Special handling for `D4_cpu_utilization_percent`.** Computed as `(D2 + D3) / D1 × 100`. On multi-core systems, this can exceed 100% (briefly, due to scheduling artefacts). We clip to `[0, 200]` then divide by 100, mapping it to `[0, 2]`. This keeps it on roughly the same scale as the other ratios while preserving the rare "supercore" values.

### 5.2 Bucket B — Passthrough (Binary) — 2 features

**Members:** `D8_memory_leak_detected`, `D11_compilation_success`.

**Why no transform.** A binary feature carries categorical information. Any centring or scaling produces non-binary values, and downstream models then treat them as continuous, which:

- For linear models, just rescales the coefficient — harmless but pointless.
- For tree models, splits become `≤ 0.5` or `≤ −0.7`, which is operationally identical to `= 0` but visually confusing.
- For distance-based models (k-NN), it changes the cost of the binary dimension relative to others — in practice, you want this dimension to count as 1 unit of distance, which is exactly what raw `{0, 1}` gives.

**Cast to int.** The CSV stores `D11_compilation_success` as `True`/`False`. We coerce to `{1, 0}` so the column is numeric and downstream operations are well-defined.

### 5.3 Bucket C — MinMax — 5 features

**Members:** `S4_cyclomatic_comp_avg`, `S8_max_nesting_depth`, `S9_num_avg_parameters`, `S12_variable_name_length_avg`, `S15_imports_count`.

**Why MinMax (and not log).** These features are bounded counts with empirically narrow ranges:

| Feature | Typical range |
|---|---|
| `S4_cyclomatic_comp_avg` | 1 – 10 |
| `S8_max_nesting_depth` | 0 – 8 |
| `S9_num_avg_parameters` | 0 – 6 |
| `S12_variable_name_length_avg` | 1 – 20 (chars) |
| `S15_imports_count` | 0 – 15 |

Applying `log1p` to a value in `[0, 10]` compresses it to `[0, 2.4]` — a 4× compression of an already-small range. The compression buys us almost nothing while making the values harder to interpret.

MinMax to `[0, 1]` keeps each feature on a tight, comparable scale without destroying distance ratios.

**Caveat.** If a future corpus produces files with `S4` reaching 50 (e.g. obfuscated or auto-generated code), this assignment should be revisited — at that point the range becomes wide enough that log compression helps.

### 5.4 Bucket D — `log1p` + StandardScaler — 14 features

**Members:**
Static: `S2_code_lines`, `S5_cyclomatic_comp_max`, `S6_num_functions`, `S7_avg_function_length`, `S10_global_variables`, `S13_magic_number_count`, `S14_error_handling_count`, `S16_num_classes`, `S17_avg_method_per_class`, `S18_inheritance_usage`.
Dynamic: `D7_memory_allocation_count`, `D9_function_call_max_depth`, `D10_function_calls_total`, `D12_runtime_error_count`.

**Why these features.** They share three characteristics:

1. **Counts** (non-negative integers, plus the average-style features which are non-negative reals).
2. **Heavy right tails** — the empirical 99th percentile is often > 10× the median.
3. **Span multiple orders of magnitude** in the corpus (`S2_code_lines` from ~10 to ~400; `D10_function_calls_total` from ~10² to ~10⁷).

**Why the pipeline (clip → log1p → standardise).**

- **Step 1: clip at 99th percentile.** Caps the influence of pathological outliers on the subsequent statistics. (Justified in §4.5.)
- **Step 2: `log1p`.** Compresses the right tail to roughly symmetric, stabilises variance (§4.4), and naturally handles zeros.
- **Step 3: StandardScaler.** Centres the now-symmetric distribution to mean 0 and rescales to unit variance.

The composition is monotonic in each step, so rank order is preserved. The output is a near-Gaussian-shaped variable with mean 0 and std 1 — directly compatible with linear models, neural networks, and PCA.

**Why not RobustScaler instead of StandardScaler.** Once we have clipped at the 99th percentile, the column has no extreme outliers, so the gain from RobustScaler vanishes. StandardScaler produces a slightly tighter, more interpretable scale (true Gaussian standardisation) when applicable.

### 5.5 Bucket E — `log1p` + RobustScaler — 4 features

**Members:** `D1_execution_time_total`, `D2_cpu_time_user`, `D3_cpu_time_system`, `D5_memory_usage_peak`.

**Why these are different from Bucket D.** They are continuous measurements (not counts), and they come from valgrind, which is **inherently noisy on short timescales**:

- `D1` is wall-clock time; OS scheduling jitter dominates for sub-millisecond programs.
- `D5` is heap peak in bytes; memory layout decisions inside libc can produce 10× variation between two runs of the same program.

These features carry genuinely informative outliers — a program that genuinely takes 2 seconds when most take 0.001 seconds is a real signal we don't want to clip away. RobustScaler retains the information that the row is an outlier (it stays at `+8.0` after scaling), while keeping the bulk of the data sensibly scaled near `0`.

**Why still use clipping.** The 99th-percentile clip is mostly a safety net here — RobustScaler already handles outliers. With small N (e.g. 30 files), the clip becomes a no-op (`Q₉₉ ≈ max`), so it costs nothing.

---

## 6. Pre-processing Pipeline

These steps run **before** the `ColumnTransformer`. They are part of the `Normalizer._preprocess` method and apply identically at fit and transform time.

### 6.1 Dropped columns
- `file` — identifier.
- `D6_memory_usage_avg` — feature was never implemented (always `None`).
- `S_uses_stdin` — flag for the extractor's own behaviour, not a code-quality signal. (It tells the *pipeline* whether a file expects synthetic stdin; it does not characterise the code.)

### 6.2 NaN handling for dynamic features

Every D-column is coerced to numeric and `NaN`-filled with **0**:

```python
df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
```

**Why 0 and not the column mean/median.** A `NaN` in a D-column means the program **did not run** (compile failure, timeout, valgrind error). The semantically correct value is **0** — there was no execution time, no memory allocation, no function call, because there was no execution. Imputing the mean would fabricate behaviour from other rows, which:

1. Conflates "did not run" with "ran with average behaviour".
2. Removes the information carried by the `D11_compilation_success` flag, which the model can use to learn the special case.

The `D11` flag remains as the binary marker of which rows are zero-by-virtue-of-failure vs zero-by-virtue-of-actual-zero-measurement.

### 6.3 Type coercion for binary features

`D11_compilation_success` is stored as `True`/`False` (strings or bools depending on the CSV reader). We coerce to `{0, 1}`:

```python
bool_map = {"True": 1, "False": 0, True: 1, False: 0}
df[c] = df[c].replace(bool_map).fillna(0).astype(int)
```

### 6.4 D4 special handling

```python
df["D4_cpu_utilization_percent"] = (
    df["D4_cpu_utilization_percent"].clip(lower=0, upper=200) / 100.0
)
```

- **Clip lower at 0**: utilisation cannot be negative; values < 0 are measurement glitches.
- **Clip upper at 200**: ≥ 100% is legitimate on multi-core; ≥ 200% is almost certainly a `D1 ≈ 0` floating-point artefact (because `D4 = (D2 + D3) / D1 × 100`).
- **Divide by 100**: brings the feature onto the same `[0, 2]` scale as the other ratios.

---

## 7. Information Preservation — Mathematical Argument

This section proves that the chosen transforms preserve the information used by typical ML models.

### 7.1 Rank order under monotonic transforms

**Claim.** If `f` is strictly monotonic, then for any two values `xᵢ`, `xⱼ` with `xᵢ < xⱼ`, we have `f(xᵢ) < f(xⱼ)`.

This is the definition of strict monotonicity. **All five transforms** in our pipeline (MinMax, StandardScaler, RobustScaler, `log1p`, percentile clip up to the threshold) are monotonic in each column.

**Implication.** Any model whose decision boundary depends only on rank order — decision trees, random forests, gradient boosting, rank-based statistics — sees **the same information** before and after normalization.

### 7.2 Pearson correlation under affine transforms

**Claim.** For any constants `a, b, c, d` with `a, c ≠ 0`:

  `Pearson(aX + b, cY + d) = sign(ac) · Pearson(X, Y)`

**Proof.**

  `Cov(aX + b, cY + d) = E[(aX + b − aμ_X − b)(cY + d − cμ_Y − d)]`
                       `= E[a(X − μ_X) · c(Y − μ_Y)]`
                       `= ac · Cov(X, Y)`

  `σ(aX + b) = |a| · σ(X)`, similarly for `Y`.

So
  `Pearson(aX+b, cY+d) = ac · Cov(X, Y) / (|a| |c| σ_X σ_Y) = sign(ac) · Pearson(X, Y)`. ∎

**Implication.** MinMax, StandardScaler, and RobustScaler are all affine with `a > 0`, so they preserve Pearson correlation **exactly**. The bucket assignment within Bucket A vs C vs D vs E does not change the linear structure of the data — only `log1p` does.

### 7.3 Spearman correlation under monotonic transforms

**Claim.** Spearman correlation is invariant under any strictly monotonic transformation.

**Proof.** Spearman is defined as the Pearson correlation of ranks: `Spearman(X, Y) = Pearson(rank(X), rank(Y))`. A strictly monotonic transformation preserves ranks (§7.1), so `rank(f(X)) = rank(X)`, and the Pearson correlation of ranks is unchanged. ∎

**Implication.** `log1p` followed by any affine transform preserves Spearman correlation **exactly**. So the rank-based information used by tree models, monotonic relationship detection, and non-parametric tests is fully preserved through Bucket D and E.

### 7.4 What `log1p` *changes*

Since `log1p` is **non-affine**, it does change Pearson correlation between transformed columns. This is **deliberate**: it makes Pearson correlation a more honest measure of relationship strength on heavy-tailed data.

**Concrete example from this project.** In our 30-file pipeline run:
- `corr(D7_memory_allocation_count, D10_function_calls_total)`:
  - **Raw:** 0.88 — dominated by a few outlier rows where both features are simultaneously huge.
  - **After log1p + standardise:** 0.81 — a more representative measure of the relationship across all 30 rows.

The 0.07 drop is exactly the contribution of the outliers. Tree models would have ignored the difference (rank order is identical); for linear models, the post-normalization correlation is the one to trust.

---

## 8. Edge Cases

### 8.1 Zero-variance columns

When a feature is constant across the training set (e.g. `S19_encapsulation_score = 0` for every row in a procedural-only corpus), naively applying StandardScaler would give `0/0 = NaN`. sklearn's scalers internally use `_handle_zeros_in_scale`, which replaces `σ = 0` with `σ = 1`, so a constant column passes through as the constant value 0. Our pipeline relies on this safety net rather than re-implementing it.

### 8.2 Compilation failures

When `D11_compilation_success = False`, all D-features are set to **0** (§6.2). This is enforced both in the upstream `DynamicAnalyzer.analyze()` method (recently patched to return 0 instead of `None`) and as a defensive `fillna(0)` in the Normalizer.

### 8.3 Small-sample percentile clipping

With N = 30 rows, the empirical 99th percentile equals the maximum, so clipping is a no-op. It becomes meaningful at N ≥ 100. The pipeline is correct in both regimes; clipping is just a cheap insurance policy that activates on larger corpora.

---

## 9. Empirical Validation

The pipeline was run end-to-end on **30 test files** producing three correlation heatmaps (raw, normalized, and the difference). Key findings:

### 9.1 Maximum correlation shift: 0.43

The largest absolute change in any pairwise correlation between raw and normalized data is **0.43**. This indicates that on this corpus, normalization meaningfully redistributes correlation strength — outlier-driven inflations get tempered, and genuine relationships become clearer.

### 9.2 The "blue diagonal" in the dynamic block

Two strong negative correlations dominate the dynamic-feature region:

| Pair | Raw r | Normalized r | Source |
|---|---|---|---|
| `D1 ↔ D4` | −0.98 | −0.98 | `D4 = (D2+D3) / D1 × 100` — algebraic dependency |
| `D2 ↔ D3` | −0.96 | −0.97 | Total CPU time roughly fixed; user/system split sums to constant |

Both are **measurement artefacts** of running sub-millisecond programs, not properties of the code. Normalization does **not** change them — and correctly so, since the relationship is structural in the construction of the features, not a consequence of distributional skew.

### 9.3 Healthy positive correlations preserved

The static "size-cluster" — `S2_code_lines`, `S5_cyclomatic_comp_max`, `S6_num_functions`, `S7_avg_function_length`, `S13_magic_number_count` — shows the expected positive correlations both pre- and post-normalization. log1p compresses the magnitudes but preserves the rank structure (§7.3).

### 9.4 `D7 ↔ D10` correlation tempered from 0.88 to 0.81

A textbook example of normalization improving honesty: the raw correlation is inflated by a few outlier rows; after log1p, the correlation reflects the typical relationship across the bulk of the data.

---

## 10. Limitations and Future Work

1. **Pearson on raw heavy-tailed data is misleading.** For pre-normalization analysis, Spearman correlation would give a better picture of the rank-based relationships. We use Pearson because comparing it pre- and post-normalization is exactly what shows the value of normalization.

2. **Small N (30–100 rows) makes correlation estimates noisy.** Many cells in the heatmap have wide confidence intervals; differences between raw and normalized correlations of `< 0.1` are likely below the noise floor. A permutation test would give per-cell p-values but is overkill for the current scope (would require multiple-comparisons correction across ~435 pairs).

3. **The dynamic-feature artefacts (`D1↔D4`, `D2↔D3`) cannot be fixed by normalization.** They are properties of the measurement regime (sub-millisecond programs) and the feature construction (D4 is a function of D1, D2, D3). Resolution requires either (a) longer-running test programs, or (b) dropping one feature from each redundant pair before training.

4. **Bucket assignments are based on the theoretical character of each feature, not the empirical distribution on the current corpus.** When the corpus changes (e.g. richer OOP examples), the `Normalizer` must be **refit**; the bucket plan stays the same, but the learned parameters (means, IQRs, clip thresholds) must be recomputed.

5. **Multicollinearity is not addressed by normalization.** Features like `S2_code_lines` and `S6_num_functions` will remain correlated post-normalization. Linear models will need regularization (Ridge / L2) or feature selection on top of normalization. Tree models do not need this.

---

## Summary

The 30 features are partitioned into 5 buckets by statistical character:

| Bucket | Transform | Purpose |
|---|---|---|
| A — bounded ratios | passthrough | preserve `[0, 1]` interpretability |
| B — binary | passthrough | preserve binary semantics |
| C — small bounded counts | MinMax | uniform `[0, 1]` scale, no compression needed |
| D — heavy-tailed counts | clip + log1p + StandardScaler | tame skew, equalise scale, near-Gaussian output |
| E — continuous measurements | clip + log1p + RobustScaler | tame skew, robust to outliers |

Each transform is mathematically motivated: MinMax/StandardScaler/RobustScaler are affine and preserve correlations; `log1p` is monotonic and preserves Spearman; clipping and the choice of robust statistics defend against the dominant noise source (valgrind-induced outliers). The composition delivers a feature matrix that is comparable across columns, robust to outliers, and information-preserving for both rank-based and linear models.
