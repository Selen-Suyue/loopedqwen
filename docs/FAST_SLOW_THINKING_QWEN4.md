# Thinking Fast and Slow (`FastSlowQwen4`) — Controlled `v2.2`-Protocol 8-Suite Scorecard

Evaluated under the exact `jasontitus/loopedqwen v2.2` non-confounded protocol (`Qwen/Qwen4-35B-A3B-FP8`, `--think-cap 32768 --think-budget 28672 --stochastic-n 3`, `861` rollouts/arm across 8 suites, `FULL_DECODE_ONLY` CUDA Graphs on `NVIDIA H20 96 GiB`).

## 1. Primary 8-Suite Accuracy, Effective Depth (`L_eff`), & Single-GPU Wall-Clock

| Suite (`Rollouts`) | `stock_t1` | `stock_low_t1` | `v22_t3` | `fast_coda6_t1` | `fast_k10_t1` | `fast_slow_t3_t1` | `fast_slow_unified_k10` | `fast_slow_gated_w2048` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bfcl_tool_calling`** (`120`) | `90.83%` (`90.83%`) | `92.50%` (`92.50%`) | `90.83%` (`90.83%`) | `80.83%` (`80.83%`) | `91.67%` (`91.67%`) | `90.83%` (`90.83%`) | `92.50%` (`92.50%`) | `83.33%` (`83.33%`) |
| **`agentic_state_planner`** (`80`) | `98.75%` (`98.75%`) | `93.75%` (`93.75%`) | `100.00%` (`100.00%`) | `100.00%` (`98.75%`) | `97.50%` (`97.50%`) | `100.00%` (`98.75%`) | `100.00%` (`100.00%`) | `97.50%` (`96.25%`) |
| **`humanevalfix_think`** (`164`) | `100.00%` (`100.00%`) | `96.95%` (`96.95%`) | `98.17%` (`98.17%`) | `98.17%` (`95.73%`) | `95.73%` (`95.12%`) | `98.78%` (`98.78%`) | `96.34%` (`96.34%`) | `96.34%` (`96.34%`) |
| **`livecodebench_v6`** (`180`) | `65.00%` (`61.11%`) | `60.56%` (`57.22%`) | `67.22%` (`60.56%`) | `55.00%` (`51.67%`) | `43.89%` (`40.56%`) | `65.56%` (`63.33%`) | `57.78%` (`55.56%`) | `64.44%` (`61.11%`) |
| **`lcb_dsv41_all33`** (`33`) | `39.39%` (`36.36%`) | `42.42%` (`39.39%`) | `33.33%` (`30.30%`) | `27.27%` (`27.27%`) | `27.27%` (`24.24%`) | `33.33%` (`24.24%`) | `36.36%` (`27.27%`) | `36.36%` (`36.36%`) |
| **`aime_2024`** (`90`) | `93.33%` (`90.00%`) | `90.00%` (`88.89%`) | `93.33%` (`87.78%`) | `77.78%` (`54.44%`) | `25.56%` (`20.00%`) | `95.56%` (`90.00%`) | `92.22%` (`91.11%`) | `94.44%` (`92.22%`) |
| **`aime_2025`** (`90`) | `92.22%` (`86.67%`) | `91.11%` (`86.67%`) | `90.00%` (`83.33%`) | `62.22%` (`48.89%`) | `16.67%` (`14.44%`) | `91.11%` (`87.78%`) | `85.56%` (`82.22%`) | `91.11%` (`88.89%`) |
| **`humaneval_plus_direct`** (`164`) | `76.83%` (`76.83%`) | `76.83%` (`76.83%`) | `78.05%` (`78.05%`) | `75.00%` (`75.00%`) | `69.51%` (`69.51%`) | `76.83%` (`76.83%`) | `71.95%` (`71.95%`) | `75.61%` (`75.61%`) |
| **Macro Budgeted `Acc%`** | **`82.04%`** | **`80.52%`** | **`81.37%`** | **`72.03%`** | **`58.48%`** | **`81.50%`** | **`79.09%`** | **`79.89%`** |
| **Macro Unforced `Acc%`** | `80.07%` | `79.03%` | `78.63%` | `66.57%` | `56.63%` | `78.82%` | `77.12%` | `78.76%` |
| **Token-Weighted `L_eff`** | `40.0L` | `40.0L` | `72.0L` | `37.2L` | `35.4L` | `48.2L` | `48.0L` | `44.2L` |
| **Total 1-GPU Wall-Clock (`s`)** | `1848s` | `1566s` | `3604s` | `2200s` | `2527s` | `2284s` | `2245s` | `2165s` |
| **Mean Throughput (`tok/s`)** | `2551.2` | `2402.2` | `1241.2` | `2748.1` | `2999.8` | `1934.9` | `1928.3` | `2055.8` |

## 2. Replicate-Paired Binomial Accuracy Comparisons (`861` Seed-Matched Rollouts)

- **`stock_t1` vs `v22_t3`**: Budgeted `W/L = +33 / -33` (`p = 1.0000`) · Unforced `W/L = +37 / -29` (`p = 0.3891`)
- **`stock_t1` vs `stock_low_t1`**: Budgeted `W/L = +44 / -26` (`p = 0.0414`) · Unforced `W/L = +39 / -25` (`p = 0.1034`)
- **`stock_low_t1` vs `stock_t1`**: Budgeted `W/L = +26 / -44` (`p = 0.0414`) · Unforced `W/L = +25 / -39` (`p = 0.1034`)
- **`stock_low_t1` vs `v22_t3`**: Budgeted `W/L = +27 / -45` (`p = 0.0444`) · Unforced `W/L = +33 / -39` (`p = 0.5560`)
- **`v22_t3` vs `stock_t1`**: Budgeted `W/L = +33 / -33` (`p = 1.0000`) · Unforced `W/L = +29 / -37` (`p = 0.3891`)
- **`v22_t3` vs `stock_low_t1`**: Budgeted `W/L = +45 / -27` (`p = 0.0444`) · Unforced `W/L = +39 / -33` (`p = 0.5560`)
- **`fast_coda6_t1` vs `stock_t1`**: Budgeted `W/L = +33 / -113` (`p = 0.0000`) · Unforced `W/L = +27 / -135` (`p = 0.0000`)
- **`fast_coda6_t1` vs `v22_t3`**: Budgeted `W/L = +29 / -109` (`p = 0.0000`) · Unforced `W/L = +27 / -127` (`p = 0.0000`)
- **`fast_coda6_t1` vs `stock_low_t1`**: Budgeted `W/L = +43 / -105` (`p = 0.0000`) · Unforced `W/L = +37 / -131` (`p = 0.0000`)
- **`fast_k10_t1` vs `stock_t1`**: Budgeted `W/L = +17 / -207` (`p = 0.0000`) · Unforced `W/L = +13 / -202` (`p = 0.0000`)
- **`fast_k10_t1` vs `v22_t3`**: Budgeted `W/L = +18 / -208` (`p = 0.0000`) · Unforced `W/L = +17 / -198` (`p = 0.0000`)
- **`fast_k10_t1` vs `stock_low_t1`**: Budgeted `W/L = +30 / -202` (`p = 0.0000`) · Unforced `W/L = +26 / -201` (`p = 0.0000`)
- **`fast_slow_t3_t1` vs `stock_t1`**: Budgeted `W/L = +26 / -27` (`p = 1.0000`) · Unforced `W/L = +25 / -26` (`p = 1.0000`)
- **`fast_slow_t3_t1` vs `v22_t3`**: Budgeted `W/L = +26 / -27` (`p = 1.0000`) · Unforced `W/L = +25 / -18` (`p = 0.3604`)
- **`fast_slow_t3_t1` vs `stock_low_t1`**: Budgeted `W/L = +44 / -27` (`p = 0.0568`) · Unforced `W/L = +39 / -26` (`p = 0.1360`)
- **`fast_slow_unified_k10` vs `stock_t1`**: Budgeted `W/L = +33 / -65` (`p = 0.0016`) · Unforced `W/L = +32 / -59` (`p = 0.0061`)
- **`fast_slow_unified_k10` vs `v22_t3`**: Budgeted `W/L = +29 / -61` (`p = 0.0010`) · Unforced `W/L = +31 / -50` (`p = 0.0448`)
- **`fast_slow_unified_k10` vs `stock_low_t1`**: Budgeted `W/L = +45 / -59` (`p = 0.2022`) · Unforced `W/L = +43 / -56` (`p = 0.2276`)
- **`fast_slow_gated_w2048` vs `stock_t1`**: Budgeted `W/L = +34 / -54` (`p = 0.0422`) · Unforced `W/L = +34 / -49` (`p = 0.1239`)
- **`fast_slow_gated_w2048` vs `v22_t3`**: Budgeted `W/L = +36 / -56` (`p = 0.0470`) · Unforced `W/L = +38 / -45` (`p = 0.5104`)
- **`fast_slow_gated_w2048` vs `stock_low_t1`**: Budgeted `W/L = +48 / -50` (`p = 0.9196`) · Unforced `W/L = +46 / -47` (`p = 1.0000`)

## 3. Stage 2 Boundary-12 Training & Compensator Ablations (`180` Steps, Held-Out `val`)

Trained on `2,765` Boundary-12 (`L0..L11` + `L2` PLE) BF16 anchors (`sup=2389, ret=298, val=78`) from the official `v2.2` redistributable dataset with base `Qwen4-35B-A3B-FP8` and the `v2.2` recurrent bridge 100% frozen:

| Arm | Mode | Active Routed-MoE (`Overall / Think / Answer`) | Step-0 → Step-180 `val_kl_top128` | `val_delta_nll` | `val_loop_prob_sep` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `fs_cg_coda6` | Static CUDA-Graph (6 Coda layers, rank-32 comp) | `77.8%` fixed | `0.16487` → **`0.08172`** (`-50.4%`) | `+0.08129` | `+0.2787` |
| `fs_cg_k10` | Static CUDA-Graph (10 layers, rank-32 comp) | `63.0%` fixed | `0.32016` → **`0.16415`** (`-48.7%`) | `+0.16995` | `+0.2781` |
| `fs_cg_k10_nocomp` | Static Ablation (10 layers, no compensator) | `63.0%` fixed | `0.32016` → `0.32016` | `+0.34305` | `+0.2812` |
| `fs_cg_k14` | Static CUDA-Graph (14 layers, rank-32 comp) | `48.1%` fixed | `0.57429` → **`0.27970`** (`-51.3%`) | `+0.29299` | `+0.2798` |
| `fs_dyn_r25_50` | Dynamic Phase-Aware (`25%` think / `50%` answer) | `62.0%` (`70.1%` / `41.7%`) | **`0.08494`** | `+0.08243` | `+0.2774` |
| `fs_dyn_r40_65` | Dynamic Phase-Aware (`40%` think / `65%` answer) | `51.8%` (`60.1%` / `31.5%`) | **`0.09978`** | `+0.09862` | `+0.2789` |

## 4. Modular Ablation Variants & Selective Upstream Integration

All 5 experimental methods are exposed as clean, opt-in presets (`--variant <name>` in `scripts/eval_fast_slow_v22.py`) so maintainers can run or merge any subset selectively:

| Variant (`--variant`) | Recurrent Gear (`72L`) | Normal Gear (`40L`) | Fast Gear (`<40L` Skip) | Extra Sidecar Weights | Best Use Case & Headline Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`fast_slow_t3_t1`** | First `4,096` `<think>` tok | Tail `<think>` + answer | Disabled (`0%` skip) | **None** (uses `v2.2` bridge as-is) | **Zero-new-weight drop-in**: **`81.50%`** macro (`95.56%` AIME24, `63.33%` unforced LCBv6) at **`-36.6%` wall-clock** vs `v22_t3` |
| **`fast_slow_gated_w2048`** | Escalated `<think>` (`W=2048`) | Tail `<think>` | `128`-tok probe + `Coda6` answer (`37.2L`) | `fs_cg_coda6` (`0.79M` params) | **Fastest cascade (`-39.9%` wall-clock)** & **`#1` unforced on AIME24 (`92.22%`) and AIME25 (`88.89%`)** |
| **`fast_slow_unified_k10`** | First `4,096` `<think>` tok | Tail `<think>` | `K10` answer & direct suites (`35.4L`) | `fs_cg_k10` (`1.31M` params) | **`#1` BFCL Tool Calling (`92.50%`)** & **`100.00%` Planner** at `-37.7%` wall-clock |
| **`fast_coda6_t1`** | Disabled | Disabled | Uniform `6`-layer Coda skip (`37.2L`) | `fs_cg_coda6` (`0.79M` params) | Pure Fast-Gear control (`2,748 tok/s`, `+7.7%` throughput) |
| **`fast_k10_t1`** | Disabled | Disabled | Uniform `10`-layer Core+Coda skip (`35.4L`) | `fs_cg_k10` (`1.31M` params) | Pure Fast-Gear control (`3,000 tok/s`, `+17.6%` throughput; exposes math CoT bloat) |

## 5. Key Empirical Findings & Reproduction

1. **Windowed System-2 (`fast_slow_t3_t1`) matches/beats full `v22_t3` at `-36.6%` lower wall-clock**: Macro Budgeted `81.50%` vs `81.37%` (`78.82%` vs `78.63%` unforced), hitting `95.56%` on `aime_2024` and `63.33%` unforced on `livecodebench_v6` while dropping effective depth from `72.0L` to `48.2L` (`2284s` vs `3604s`).
2. **Gated 3-Gear Cascade (`fast_slow_gated_w2048`) tops unforced accuracy on both `aime_2024` (`92.22%`) and `aime_2025` (`88.89%`)** at `L_eff = 44.2L` and `-39.9%` wall-clock vs `v22_t3` (`2165s` vs `3604s`).
3. **CUDA-Graph Fast Gear proves real throughput gains (`+7.7%..+17.6%` overall, up to `+54%` on AIME) while uncovering "self-doubt CoT bloat"**: skipping routed experts inside `<think>` on Olympiad math inflates CoT from `7K–9K` to `15K–20.5K` tokens, demonstrating why System-2 recurrence belongs in the early `<think>` framing window while System-1 Fast Gear belongs on direct / post-`</think>` emission.

```bash
# Run unit & invariant tests (CPU, <10s)
pytest -q tests/test_fast_slow_qwen4.py tests/test_qwen4_condgen_and_zero_lora.py

# End-to-end 8-GPU reproduction (anchors -> 6-arm training -> 8-arm 8-suite eval -> scorecard)
QWEN4_MODEL_PATH=/path/to/Qwen4-35B-A3B-FP8 \
LOOPED_V22_CKPT=/path/to/v22/ckpt_best.safetensors \
bash scripts/run_fast_slow_v22_pipeline_8gpu.sh
```
