# Looped Qwen4-35B-A3B (`v2.2`) — Controlled 5-Arm (`4,305`-Rollout) Non-Confounded Scorecard

**Date:** December 7, 2026  
**Base Model:** [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (`4d35041f`, `vLLM 0.19.1rc1` / `docker.io/vllm/vllm-openai:qwen4`)  
**Adapter (`v2.2`):** [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (`12.8M` BF16 bridge parameters, **`lora_rank = 0`, `coda_lora_rank = 0`** — 100% frozen base weights, `max |tanh(g_state)| = 24.69%`, held-out `loop_gain_t2 = +0.01674` nats / `-5.49%` NLL)  
**Raw Per-Problem Outputs (`40` `.jsonl` + `40` `.summary.json` files):** [`eval_v22/` on Hugging Face](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/main/eval_v22)

---

## 1. Experimental Controls (Incorporating `@bojieli`, `@chenjiel`, & `@LiRunGuo` Audits)

1. **Zero LoRA Confound (`lora_rank = 0`):** No layer LoRAs are trained anywhere in Prelude, Core (`L12..27`), or Coda. Running `v2.2` at `T = 1` is **bit-for-bit identical** (`max_abs_logit_diff == 0.000000`) to unmodified `stock_t1` (`xhigh`). Every single accuracy or token difference in `v41_t2` (`T=2`) and `v41_t3` (`T=3`) is `100%` causal from multi-pass hidden-state recurrence across `HCWorkspaceEntry` (`L27 → L12`) and the 4 `HCCrossPassMixers` (`L15, 19, 23, 27`).
2. **Budget Forcing (`--think-cap 32768 --think-budget 28672`):** Every arm runs under an identical `32,768`-token generation limit with `28,672` tokens allowed for `<think>...</think>` and `4,096` tokens reserved for the final answer. Any rollout still thinking at token `28,672` receives Qwen's official early-stop continuation (`"\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"`) and completes its answer in the `4,096`-token reserve. Both **budgeted (`acc_pct`)** and **unforced (`unforced_acc_pct`)** scores are reported below.
3. **Multi-Seed `avg@3` (`--stochastic-n 3`) on Stochastic Suites:** `livecodebench_v6` (`60 × 3 = 180`), `aime_2024` (`30 × 3 = 90`), and `aime_2025` (`30 × 3 = 90`) run `3` seed-matched rollouts per item (`861` rollouts/arm × `5` arms = **`4,305` verified rollouts**).
4. **Low-Effort Stock Control (`stock_low_t1`):** Evaluates unmodified `Qwen4-35B-A3B-FP8` with `reasoning_effort = "low"` under the exact same `28,672`/`32,768` budget to separate genuine recurrent compression from simply prompting or fine-tuning Qwen4 into `low`-effort habits.
5. **Fixed `HumanEval+` Sandbox (`RLIMIT_AS = 8 GiB` + `OPENBLAS_NUM_THREADS = 1`):** Eliminates false OpenBLAS virtual-address OOM timeouts on 128-core hosts (`stock_t1 = 77.44%`, verified via canonical `HumanEval/0` startup self-test).

---

## 2. Primary Accuracy Scorecard — Budgeted `Acc%` (`Unforced Acc%` in Parentheses)

| Benchmark Suite (`Rollouts`) | `stock_t1` (`xhigh`, `40L`) | `stock_low_t1` (`low`, `40L`) | `v41_t2` (`T=2`, `56L`) | **`v41_t3` (`T=3`, `72L`)** | `v41_t3_cd015` (`T=3+CD`, `72L`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`bfcl_tool_calling`** (`120`) | `92.50%` (`92.50%`) | **`93.33%`** (`93.33%`) | `90.00%` (`90.00%`) | **`93.33%`** (`93.33%`) | `90.83%` (`90.83%`) |
| **`agentic_state_planner`** (`80`) | `97.50%` (`96.25%`) | `91.25%` (`91.25%`) | `96.25%` (`96.25%`) | `97.50%` (`97.50%`) | **`98.75%`** (**`98.75%`**) |
| **`humanevalfix_think`** (`164`) | `98.17%` (`98.17%`) | `98.78%` (`98.78%`) | **`99.39%`** (`99.39%`) | `98.78%` (`98.78%`) | `98.78%` (`98.78%`) |
| **`livecodebench_v6`** (`60 × 3 = 180`) | `65.00%` (`57.78%`) | `57.78%` (`52.78%`) | `56.67%` (`53.33%`) | **`66.67%`** (**`61.11%`**) | `63.33%` (`58.89%`) |
| **`lcb_dsv41_all33`** (`33`) | `36.36%` (`36.36%`) | `39.39%` (`30.30%`) | **`42.42%`** (`30.30%`) | **`42.42%`** (**`39.39%`**) | `39.39%` (`33.33%`) |
| **`aime_2024`** (`30 × 3 = 90`) | **`93.33%`** (`85.56%`) | **`93.33%`** (`86.67%`) | **`93.33%`** (**`90.00%`**) | `91.11%` (`87.78%`) | `92.22%` (`87.78%`) |
| **`aime_2025`** (`30 × 3 = 90`) | **`95.56%`** (`92.22%`) | `86.67%` (`82.22%`) | `93.33%` (`90.00%`) | `93.33%` (`85.56%`) | `92.22%` (`87.78%`) |
| **`humaneval_plus_direct`** (`164`) | `77.44%` (`77.44%`) | **`78.05%`** (`78.05%`) | `76.83%` (`76.83%`) | `77.44%` (`77.44%`) | **`78.05%`** (`78.05%`) |
| **8-Suite Macro Average** | `81.98%` (`79.53%`) | `79.82%` (`76.67%`) | `81.03%` (`78.26%`) | **`82.57%`** (**`80.11%`**) | `81.70%` (`79.27%`) |
| **Mean H100 Throughput (`tok/s`)** | `2,164.5` | **`2,298.7`** | `1,458.7` | `1,209.5` | `1,217.1` |

---

## 3. Thinking-Token Profile (`Mean / Median` `<think>` Tokens) & Sign Tests

| Benchmark Suite | `stock_t1` (`xhigh`) | `stock_low_t1` (`low`) | `v41_t2` (`T=2`) | **`v41_t3` (`T=3`)** | `v41_t3_cd015` (`T=3+CD`) | `v41_t3` vs `stock_t1` Shorter / Longer (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`agentic_state_planner`** | `2,704 / 1,853` | `402 / 374` | `1,485 / 737` | **`1,381 / 778`** (`-48.9%` / `-58.0%`) | `1,560 / 726` | **`55 / 25` (`p = 0.0011`)** |
| **`humanevalfix_think`** | `549 / 171` | `122 / 34` | `366 / 142` | **`298 / 154`** (`-45.8%` / `-9.9%`) | **`261 / 137`** (`-52.5%`) | **`96 / 50` (`p = 0.00018`)** |
| **`livecodebench_v6`** | `10,711 / 4,915` | `9,324 / 2,457` | `10,366 / 3,610` | `10,747` / **`3,738`** (`+0.3%` / `-24.0%`) | `11,109 / 4,538` | `64 / 62` (`p = 0.93`) |
| **`lcb_dsv41_all33`** | `18,396 / 28,694` | `16,982 / 28,694` | `18,976 / 28,694` | `18,033 / 28,694` (`-2.0%` / `0.0%`) | `18,885 / 28,694` | `10 / 5` (`p = 0.30`) |
| **`aime_2025`** | `7,996 / 3,765` | `7,146 / 2,317` | `7,250 / 3,377` | `8,157` / **`3,213`** (`+2.0%` / `-14.7%`) | `7,442 / 3,484` | `45 / 40` (`p = 0.66`) |
| **`aime_2024`** | `6,698 / 2,196` | `5,846 / 1,602` | `6,930 / 2,818` | `6,893 / 2,502` (`+2.9%` / `+13.9%`) | `6,576 / 2,474` | `42 / 42` (`p = 1.00`) |
| **`bfcl_tool_calling`** | `37 / 16` | `14 / 3` | `37 / 20` | `33 / 19` (`-10.6%`) | `36 / 19` | `35 / 27` (`p = 0.37`) |
| **`humaneval_plus_direct`** | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` (`p = 1.00`) |
| **Suite-Macro Mean / Med** | `5,886 / 5,201` | `4,980 / 4,435` | `5,676 / 4,925` | `5,693 / 4,887` (`-3.3%` / `-6.0%`) | `5,734 / 5,009` | **`347 / 251` (`p = 9.92e-5`)** |

---

## 4. Replicate-Paired Binomial Accuracy Comparisons (`861` Seed-Matched Rollouts / Arm)

- **`v41_t3` (`T=3`) vs `stock_t1` (`xhigh`):**
  - **Budgeted:** Pooled `W/L = +31 / -28` (`p = 0.795`) — **statistical accuracy parity** (`+0.59 pp` macro; `livecodebench_v6` `16/13` `p = 0.71`, `lcb_dsv41_all33` `4/2` `p = 0.69`, `agentic_state_planner` `2/2`, `humanevalfix_think` `3/2`, `bfcl_tool_calling` `1/0`, `aime_2024` `3/5`, `aime_2025` `1/3`, `humaneval_plus_direct` `1/1`).
  - **Unforced:** Pooled `W/L = +35 / -29` (`p = 0.532`, `+0.58 pp` macro; `livecodebench_v6` `61.11%` vs `57.78%`, `W/L = 16/10`, `p = 0.33`).
- **`v41_t3` (`T=3`) vs `stock_low_t1` (`low`):**
  - **Budgeted:** Pooled **`W/L = +55 / -30` (`p = 0.0088`)** — **statistically significant `+2.75 pp` macro gain** (`livecodebench_v6` `66.67%` vs `57.78%`, `W/L = 28/12`, `p = 0.0166`; `aime_2025` `93.33%` vs `86.67%`, `W/L = 9/3`; `agentic_state_planner` `97.50%` vs `91.25%`, `W/L = 7/2`).
  - **Unforced:** Pooled **`W/L = +53 / -27` (`p = 0.0049`, `+3.44 pp` macro)**.
- **`v41_t3` (`T=3`) vs `v41_t2` (`T=2`):**
  - **Budgeted:** Pooled **`W/L = +55 / -34` (`p = 0.0334`)** — **statistically significant `+1.54 pp` multi-pass gain** from Pass 2 to Pass 3 using identical zero-LoRA weights, driven by `livecodebench_v6` jumping **`+10.00 pp` (`56.67% → 66.67%`, `W/L = 34/16`, `p = 0.0154`)**.
- **`stock_low_t1` (`low`) vs `stock_t1` (`xhigh`):**
  - **Budgeted:** Pooled **`W/L = +37 / -59` (`p = 0.032`)** (`-2.16 pp` macro accuracy loss in exchange for shorter `<think>` traces: `571 / 86` shorter, `p = 9.84e-89`).

---

## 5. Key Takeaways & Deployment Guidance

1. **No general accuracy lift over full-budget `stock_t1` (`xhigh`):** Under `28,672` budget forcing and `avg@3` replication, `v41_t3` (`82.57%`) and `stock_t1` (`81.98%`) are statistically tied (`p = 0.795`). Our earlier single-seed `v1.0` `+18.3 pp` jump on `LiveCodeBench v6` (`n=60`) came from single-sample variance plus unforced cap truncation.
2. **Removing LoRAs (`lora_rank = 0`) opens Qwen4's recurrent gates `13×` wider (`24.69%` vs `1.9%`) and prevents collapsing into `stock_low_t1`:** Pure zero-LoRA recurrence reduces held-out NLL by `-5.49%` (`0.000000` `T=1` drift) and beats `stock_low_t1` (`p = 0.0088`) and `T=2` (`p = 0.0334`).
3. **Task-dependent causal CoT compression & wall-clock rule of thumb:**
   - **Use `T = 3` (`v41_t3`) for structured multi-step planning, agentic state/tool workflows, and code repair** (`-46%` to `-49%` mean thinking tokens, `~9%` faster end-to-end wall-clock despite `1.79×` per-token FLOPs, and `~46%–49%` less KV-cache memory at `97.5%–98.8%` accuracy).
   - **Use `T = 1` (stock) for open-ended Olympiad math and competition coding** until RLVR (`GSPO`) recurrence training is applied: on `AIME` and `LiveCodeBench v6`, median tokens drop `-15%` to `-24%`, but mean tokens remain flat (`~0%`) due to `28.7K`-cap tail saturation, making `T = 3` `~1.8×` slower in wall-clock for statistically identical accuracy.
