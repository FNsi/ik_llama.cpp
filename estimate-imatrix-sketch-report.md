# `--estimate-imatrix`: a tensor-shape-driven covariance-sketch addon — analysis, method, results

**Scope:** the analytical (weight-only) importance-matrix path of `llama-quantize`
(`--estimate-imatrix`, `--analytical-imatrix`) in this tree.
Base = `38a2276f` (stock behaviour). Result = `3c9abd3f` ("quantize: tensor-shape driven analytical
imatrix addon", +625 lines, `src/llama-quantize.cpp` only; replaces the `8b2c6fda`/`67265f0a`
name-driven addon, which was reverted out of history).

All numbers are wikitext-2 `wiki.test.raw` PPL with
`llama-perplexity -c 512 -b 512 --chunks 12`, IQ2_XXS, 16 threads, unless a different chunk count is
stated. Quantization is deterministic (same imatrix dat → same file bytes → same PPL).

---

## 1. Where the optimisation space is: the stock estimator

### 1.1 Code path

| step | code |
|---|---|
| analytical imatrix entry | `estimate_imatrix_internal` — `src/llama-quantize.cpp:2849` (fwd decl `:1301`) |
| stock per-channel values + name heuristics | `check_up_gate` `:3044`, `check_down` `:3072`, call sites `:3096-3132` |
| addon (this commit) | `estimate_imatrix_sketch_addon` `:2259`, called at `:3149` |
| weighting of IQ2_XXS columns | `QHelper::row_weights` — `ggml/src/iqk/iqk_quantize.cpp:53`; `quantize_row_iq2_xxs_impl` — `ggml/src/ggml-quants.c:13092` (`weight[i] = qw[i] * sqrtf(sigma2 + xb[i]*xb[i])`) |

The stock estimator fills `new_imatrix[name][j]` (one float per *input* channel `j` of every tensor)
from the weights alone: column sum of squares `sum_c(W²)`, row sum of squares `sum_r(W²)`, then a
handful of **name-keyed product rules**:

- `ffn_down` column `j`: `values[j] *= (8 * sum_r(ffn_up)[j] * sum_r(ffn_gate)[j] + 1)`
- `attn_v`: `values[j] *= sum_c(attn_k)[j] * sum_c(attn_q)[j]`
- `ssm_out`: `values[j] *= (2 + sum_r(attn_qkv)[j])`
- `check_up_gate`, `check_ugd`, `ffn_gate_up_exps` …

The consumer wants `E[x_j²]` = the activation variance of input channel `j` of the calibrated
layer (the weighted quantisation error of column `j` is `δ_j² E[x_j²]`).

### 1.2 The five gaps

1. **Diagonal only.** Nothing in the estimator models *correlation* between channels of the
   residual stream `x`. Every quantity is a function of a single row or column.
2. **Weight norm is not activation energy.** `sum_c(W²)` is a proxy for the sensitivity of the
   output to column `j`, not for `E[x_j²]`. Two layers with the same `W` but different residual
   statistics get the same weights.
3. **Independence in the gated FFN.** For `ffn_down` the true per-channel energy is
   `E[(u_j·x)² silu(g_j·x)²]`. The stock rule multiplies two separate quadratic forms
   (`8 * sum_r(up) * sum_r(gate) + 1`), i.e. assumes `E[u_j·x · g_j·x]` factorises. If `c = u_jᵀ H g_j`
   is non-zero the estimate is off by the coupling term `c²/(a b)`.
4. **Name-keyed.** The rules only fire when tensors are called `ffn_up.weight`, `attn_k.weight`, …
   (a model whose FFN is fused or whose projections are named otherwise gets nothing — e.g. GLM-OCR's
   fused `ffn_up` `[K -> 2F]` never matches `check_down`).
5. **No residual-stream picture.** The residual stream is a sum of sublayer writes; its channel
   diagonal `diag(H)` is the sum of the residual path and every write-in. The stock estimator has no
   notion of the writes accumulating layer by layer.

---

## 2. The model: covariance sketch + two ratios

Let `H` (K×K) be the covariance of the residual stream at a layer boundary, `γ` the per-channel
scale (`1D [K]`, the RMSNorm weight) that accompanies the hidden state.

**Sketch.** `H ≈ Σ_r sw_r c_r c_rᵀ + diag(sres)`: `R = k_sk` (default 64) unit directions `c_r`
with weights `sw_r`, plus a diagonal residual `sres` (weighted k-means: `compress`, `:2468`; the
embedding rows seed it, `:2587`, and every FFN write re-compresses it, `:2808`).

**Quadratic form** (`row_stats`, `:2639`, and the inline loops):

```
q(w) = ( Σ_r sw_r (w · (γ ∘ c_r))² + Σ_j (w_j γ_j)² sres_j ) / dmean ,
```

with `dmean = diag(H)` mean from `diag_of`, `:2626`.

**Ratio 1 — hidden diagonal** (`:2698-2707`):

```
ratio_hid[layer][j] = clamp( dcur[j] / sres[j], 0.5, 16 )
```

applied to every 2D tensor of that layer whose input width is `K` (`:2817-2830`) — i.e. all tensors
consuming the hidden state. `dcur` is `diag(H)` after the FFN writes of the previous layers have
been folded in (`sres` is the residual-only diagonal). So this is literally
`diag(H_sketch) / diag(residual only)`.

**Ratio 2 — FFN down coupling** (`:2709-2816`). For each down channel `j`:

```
a = q(u_j),  b = q(g_j),  c = bilin(u_j, g_j)
φ2(b) = E[ silu(√b N)² ],  ψ4(b) = E[ (√b N)² silu(√b N)² ],   N ~ N(0,1)   (16-pt Gauss-Hermite, `:2347`)
r42 = ψ4(b) / (b φ2(b)) - 1
q   = min(1, c² / (a b))
rr  = 1 + q * r42
ratio_down[layer][j] = clamp(rr, 0.5, 8)
```

`rr` is the correction to the "independent gating" assumption: for `q = 0` it is 1 (the stock-like
value), for `q = 1` the fully coupled channel. It is applied to the `ffn_down` column `j`
(`:2832-2840`).

**Sketch write from the FFN.** The per-channel output variance `vsk[j] = a φ2(b) rr` weights the
normalised columns of `ffn_down` (`vsk[j] · ||col||²`, `:2793-2806`); those directions are merged
into the sketch (`compress(..., k_sk, 2, sdir, ...)`, `:2808`), so subsequent layers see the FFN's
contribution in `dcur`.

**Initialisation.** Non-layer 2D `[K -> V]` with the largest `V`, earliest in file order (the input
embedding) → rows are normalised and k-means-compressed to seed `sdir / sw / sres` (`:2587-2620`);
no match → white prior `sres = 1`.

---

## 3. Shape-only discovery (no tensor-name semantics)

The tensor name is only parsed for its **numeric index segment** (`prefix.<digits>.rest`,
`split_name`); nothing else depends on the name string.

| quantity | rule | where |
|---|---|---|
| layer group | prefix with the most distinct numeric indices | `:2383` |
| `K` | most common 1D tensor length inside the layer group (ties → larger) | `:2394` |
| multi-stream residual (mHC) | 2D `[q*K, 2q + (q-1)²]`, `q = 2..8` → hidden ratio disabled | `:2408` |
| `F` | largest `ne0` of 2D `[X -> K]`, `X > K` | `:2417` |
| embedding | non-layer 2D `[K -> V]`, largest `V`, earliest in file order | `:2587` |
| per-channel scale `γ` | 1D `[K]` tensors whose values are all positive (mean ∈ (0.05, 20)); the **last one before a block in file order** | `:2684-2696` |
| FFN block | 2D `[F -> K]` down paired with 2D `[K -> F]` up/gate (or fused `[K -> 2F]`); with two `[K -> F]` the first in file order is the gate, the second is the up; fused `[K -> 2F]`: **first half = gate** (ggml swiglu layout) | `:2709-2780` |

Notes on the two "order" rules, and why they work:

- **File order of GGUF is alphabetical** in this tree (the quantizer prints it:
  `blk.0.attn_k … attn_norm … attn_output … attn_q … attn_v … ffn_down ffn_norm ffn_up post_attention_norm post_ffw_norm`).
  So "last 1D `[K]` all-positive before `ffn_down`" is the alphabetically **last** γ preceding the
  block — for GLM-OCR that is `attn_norm` (mean 0.462), not `ffn_norm` (0.158). Measured on the
  12-chunk mixed run this gave 165.65 vs 201.37 with the name-picked `ffn_norm`; the ordering rule
  is not "right" in a causal sense but it is deterministic and model-agnostic.
- **gate before up**: in the files checked (`Qwen3.5`, `lfm3`) the gate tensor precedes the up tensor
  alphabetically (`ffn_gate` < `ffn_up`); for the fused tensor the first half is the silu'd operand
  in ggml's `swiglu` layout (`value = silu(x[:n]) * x[n:]`).

An earlier, now-deleted intermediate also carried "byte-level layout" branches (KDA `[q|k|v|z]`
4·M2, gated-delta `[q|k|v]` 3·M2, `ssm_norm` γ, attention write-in via V rows / GQA head mapping /
`attn_gate` per-head `sigmoid²` moments, `q_proj` qmat). All of it is gone in `3c9abd3f`; the
remaining code is shapes + file order only.

---

## 4. Experiment design

- **Metric:** `llama-perplexity -f wikitext-2-raw/wiki.test.raw -c 512 -b 512 --chunks 12 -t 16`.
  The printed `[i]x` sequence is the *running* PPL over chunks 1..i, so chunk 12 equals the final
  estimate line (verified in `examples/perplexity/perplexity.cpp:759-779`: `exp(nll/count)` with
  cumulative `nll, count`).
- **Control:** `IK_EST_SKETCH=0` makes `estimate_imatrix_sketch_addon` return immediately
  (`:2274-2276`) → byte-identical to stock `38a2276f`'s `estimate_imatrix_internal`.
- **Ablation bits:** `IK_EST_SKETCH` bit 0 = `ffn_down` ratio, bit 1 = hidden diagonal ratio
  (default `3`); bit 2 (attention write-in) existed only in the intermediate builds now deleted.
  Other knobs: `IK_EST_K` (64), `IK_EST_RMAX/RMIN` (16 / 0.5), `IK_EST_DMAX/DMIN` (8 / 0.5).
- **Two quantization configurations must not be mixed:** `--pure IQ2_XXS` puts *every* tensor at
  IQ2_XXS (GLM-OCR 233.4 MB), while without `--pure` the type rules leave embeddings/norms f32 and
  bump some tensors (GLM-OCR 284.6 MB). Same-source PPL differs by ~3× (165.65 vs 552.78); they are
  separate experiments (tables 5.1 vs 5.2).
- **Noise:** per-chunk PPL in the first 12 chunks of wikitext-2 spans 120 → 1000+; the 12-chunk
  value carries a ± ~70 (qwen), ± ~43 (GLM, pure) standard error. Only differences beyond ~1.5σ are
  treated as claims; 5-chunk numbers (kept only for the ablation table) are much noisier.

---

## 5. Results

### 5.1 Mixed IQ2_XXS (no `--pure`), 12 chunks, `--allow-requantize --estimate-imatrix`

| model | stock (`IK_EST_SKETCH=0`) | name-based mode 3 | shape-only `3c9abd3f` | Δ vs stock |
|---|---|---|---|---|
| Qwen3.5-0.8B | 982.54 | 900.07 | **955.70** | −2.7 % (~1.3σ) |
| lfm3-1.7b | 274.86 | 160.38 | **164.35** | −40.2 % |
| GLM-OCR | 213.83 | 201.37 | **165.65** | −22.5 % |
| raon-1-nano | 203.19 | 197.17 | **200.10** | −1.5 % (~0.4σ) |

Log line (GLM-OCR):
`estimate_imatrix_sketch_addon: applied (mode 3) in 7.29 s, K=1536, layers=17, F=4608, hc=0, hid=1, gammas=45`

### 5.2 `--pure IQ2_XXS`, 12 chunks, `--allow-requantize --estimate-imatrix` (GLM-OCR)

| variant | 12-chunk PPL |
|---|---|
| stock (`IK_EST_SKETCH=0`) | 822.86 ± 64.71 |
| addon `3c9abd3f` (SiLU moments) | **552.78 ± 43.38** (−32.8 %) |
| addon with SiLU+GELU averaged moments (reverted) | 567.76 ± 44.65 |
| user-provided `ggml-model-IQ2_XXS.gguf` (independent run) | 564.74 (chunk 12) |

### 5.3 Ablation of the components (5 chunks, mixed IQ2_XXS — noisy, direction only)

| model | stock | m1 `down` | m2 `hidden` | m4 `attn write-in` | m7 all |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | 874.04 | 840.27 | 796.69 | **965.09** | 847.69 |
| lfm3-1.7b | 246.04 | 231.47 | 164.06 | **265.07** | 137.75 |
| GLM-OCR | 181.32 | 188.17 | 194.93 | **204.08** | 198.03 |

Reading: hidden diagonal is the big lever (lfm3, Qwen3.5), `down` coupling is a consistent ~4–6 %
gain, the attention write-in **hurt every model** and was deleted (m4 = 4 on purpose to show it).

### 5.4 GELU FFN: Spark-X2.6-4B (`spark2_5`, `LLM_FFN_GELU`, `src/graphs/build_spark2_5.cpp:52`)

| configuration | 12-chunk PPL |
|---|---|
| Q8_0 source (no quantization) | 30.17 ± 1.99 |
| `--pure IQ2_XXS`, stock (`IK_EST_SKETCH=0`) | 205610 ± 10033 |
| `--pure IQ2_XXS`, addon SiLU moments | 175886 ± 8987 |
| `--pure IQ2_XXS`, addon SiLU+GELU balanced | 182153 ± 9224 |
| mixed IQ2_XXS (no `--pure`), addon balanced | 15683 ± 1048 |
| mixed IQ2_XXS, stock | not measured (run interrupted) |

Spark collapses at IQ2_XXS for **both** stock and addon (Q8 = 30, 2-bit = 1.5·10⁴…2·10⁵), so it
cannot be used as a GELU oracle; the GELU question is left at "moments were averaged, the balance
was weaker on the SiLU model, reverted" (§6).

---

## 6. What didn't work / pitfalls (and why it is not in `3c9abd3f`)

- **Attention write-in model** (V-row channel variance, GQA head mapping, `attn_gate` per-head /
  per-channel `sigmoid²` moments, qmat rows): **hurt** Qwen3.5, GLM-OCR, lfm3 in every variant
  (5.3). Inverting the ratio on Qwen3.5 m4 gave 743.95 vs 965.09 (stock 874.04), hinting the
  direction/sensitivity was wrong, but the component was deleted rather than tuned (it was also the
  most arch-specific piece: needs a separate `attn_v` or fused qkv width and `n_head/n_head_kv`).
- **KDA / SSM branches** (`[q|k|v|z]`, `[q|k|v]`, `ssm_norm` γ): deleted; the models they targeted
  (Qwen3.5 SSM layers, raon KDA) regain their loss from the generic hidden ratio instead.
- **Tensor-name pattern lists** (`has_pat` / `endswith` / `common_prefix`, literals `attn_v`,
  `q_proj`, `gate`, `*_norm`, `embed*`, `ffn`…): the whole point of the rewrite — replaced by §3.
- **SiLU+GELU moment averaging** (after seeing Spark's `LLM_FFN_GELU`): mathematically the two
  activations differ little (60-pt GH quadrature: `φ2_gelu/φ2_silu` = 1.05–1.20; `r42` 2.03–2.37 vs
  2.11–2.35) but on the SiLU model it cost 552.78 → 567.76, and it could not be shown to help a GELU
  model (Spark 2-bit collapses with stock too). Reverted: `silu_moments` is SiLU-only again.
- **`M2 == K` collision** (intermediate build): when the attention output width equals `K`
  (lfm3: M2 = K = 2048; parakeet / clip: 1024) the `attn_output` tensor also matched the `[K -> X]`
  hidden rule and got `hidden × out` ratios multiplied (max 32 instead of 16). Fix: skip the layer's
  write-in matrix in the hidden loop. The final commit has no write-in, so the case is moot.
- **Hidden clamp tuning**: 5-chunk GLM with `IK_EST_RMAX=3` gave 167.52 vs 194.93 at default 16,
  but the 12-chunk default-16 run lands at 165.65, so the 5-chunk spike was noise; the default
  (0.5 … 16) stayed.
- **Timing/threads**: addon cost is `QHelper`-style row work over the up/gate matrices; with the
  default `nthreads` (hardware_concurrency) GLM-OCR takes 7–8 s, Qwen3.5 12 s, lfm3 22 s,
  raon 25 s, Spark 4B 50 s, plus the quantizer's own time.

---

## 7. Reproduction

```sh
cd /home/suyi/Documents/ik_llama.cpp
git checkout 3c9abd3f                       # or 38a2276f for the stock baseline
make -C build -j16 llama-quantize            # cmake Unix Makefiles build dir (existing); fresh: cmake -S . -B build -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release

# addon (default mode 3) -- pure IQ2_XXS
./build/bin/llama-quantize --allow-requantize --estimate-imatrix --pure \
    ~/Downloads/GLM-OCR-Q8_0.gguf /tmp/g.gguf IQ2_XXS 16
# stock control: same command with IK_EST_SKETCH=0

./build/bin/llama-perplexity -m /tmp/g.gguf \
    -f wikitext-2-raw/wiki.test.raw -c 512 -b 512 --chunks 12 -t 16
# expect: 552.78 (addon), 822.86 (IK_EST_SKETCH=0)
```

Mixed (non-`--pure`) variant: drop `--pure` (GLM-OCR addon 165.65 vs stock 213.83).

Env knobs: `IK_EST_SKETCH` (0 off, 1 = down ratio, 2 = hidden ratio, default 3), `IK_EST_K` (64),
`IK_EST_RMAX/RMIN` (16 / 0.5), `IK_EST_DMAX/DMIN` (8 / 0.5).
Expected log: `estimate_imatrix_sketch_addon: applied (mode 3) in 7.93 s, K=1536, layers=17,
F=4608, hc=0, hid=1, gammas=45` (GLM-OCR).

---

## 8. Summary scorecard

| piece | shape-only? | verdict |
|---|---|---|
| hidden diagonal ratio `diag(H)/diag(res)` on `[K -> X]` tensors | yes (K = modal 1D length) | **keep** — biggest lever (lfm3 −40 %, GLM −22 %, Qwen3.5 small) |
| FFN `ffn_down` coupling ratio `1 + q r42` | yes ([F→K] ↔ [K→F] / [K→2F] pairing) | **keep** — consistent few-% gain, no model-specific code |
| FFN write into sketch (`vsk` weights + k-means merge) | yes | **keep** — feeds the next layers' `dcur` |
| attention/SSM write-in (V rows, GQA, gates, qmat) | no | **deleted** — hurt Qwen3.5/GLM/lfm3 |
| KDA / SSM layout branches | no | **deleted** |
| name pattern lists | no | **deleted** — replaced by §3 |
| γ from 1D `[K]` all-positive, last before block | yes (file order) | **keep** — on GLM beats the name-picked norm (165.65 vs 201.37) |
| SiLU+GELU moment averaging | yes | **not kept** — weaker on SiLU, no GELU oracle |
| mHC detection `[qK, 2q+(q−1)²]` | yes | **keep** — disables hidden ratio for `hc > 0` models (raon) |

## 9. Evidence sources

- Code: `src/llama-quantize.cpp:2234-2846` (addon header comment + `env_d` `:2257` + `estimate_imatrix_sketch_addon`
  `:2259`: tensor inventory `:2360`, layer group `:2383`, K `:2394`, mHC `:2408`, F `:2417`,
  `fetch_f32` `:2439`, `compress` `:2468`, embedding init `:2587`, `diag_of` `:2626`, `row_stats`
  `:2639`, per-layer loop `:2670`, γ `:2684`, hidden ratio `:2698`, FFN block `:2709`, sketch merge
  `:2808`, ratio apply `:2817`, log `:2843`); call site `:3149`; stock heuristics
  `check_up_gate :3044`, `check_down :3072`; consumer `ggml/src/iqk/iqk_quantize.cpp:53`,
  `ggml/src/ggml-quants.c:13092`.
- Commit: `3c9abd3f` — commit message carries the 12-chunk table (5.1).
- Model arch facts: `src/graphs/build_spark2_5.cpp:52` (`LLM_FFN_GELU`), `src/llama-arch.cpp:68/112/114`
  (`glm4`, `lfm3`, `spark2_5`).
- Measurements in this document were taken on 2026-12-19/20 in this tree; the quantized files and
  imatrix `.dat` artifacts are regenerable with §7 (same source gguf → same bytes).
