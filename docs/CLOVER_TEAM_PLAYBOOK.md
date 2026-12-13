# Clover Team Structure, On-Demand Recruitment & Production-Line Playbook

> **Core Philosophy — Inclusion Over Hype, Never Blind Scaling:**
> We do not believe humans are obsolete, and we do not treat frontier AI as superintelligence. Neither extreme works alone. Instead, **inclusion** is what makes a Clover Team deliver faster and at a fraction of the cost of any single system:
> 1. **Human Intelligence (`Santhosh — Architect`):** Sets purpose, simplicity, accountability, and real-world taste — spotting what feels off on the very first piece and deciding honestly when an approach (like narrative stories) should be set aside in favor of plain truth.
> 2. **Frontier Coordination & Gatekeeping (`Carbon — Lead` + `Claude Opus 5.5 — Gatekeeper`):** Carbon leads orchestration, deterministic tooling (*using deterministic API/math checks where LLMs shouldn't guess*), and `0B` code gates; Opus 5.5 serves as the independent final quality gatekeeper at constant `O(1)` oversight cost.
> 3. **Core GPU Engineers & On-Demand Specialists (`Up to 24 × Qwen4-35B-A3B-HG4` across `6` rented `4× RTX 3090` nodes @ `$0.80–$1.20/hr`, `$0` per million tokens):** `Qwen4-HG4` engineers carry bulk screening and writing across GPUs added mid-flight based on observed progress, while dedicated specialists (such as `Z-Image-Turbo` rendering ~3,000 visuals at `~1.2s/image`) are recruited strictly for their phase and released immediately after. **We hire the right expert for each job — never handing work to just anyone or overloading one model simply because it can.**

---

## 1. The Team Roster & Right-Expert Principle

Across all Clover projects (not just Science Atlas), we never spawn generic subagent clones or overload one model with every task:

| Role | Who | Responsibility |
|---|---|---|
| **1. Lead** | **`Carbon`** | Orchestrates the system, aligns upfront plans with the Reviewer & Architect, builds deterministic API pre-fetchers ("use legs before hands" — `NCBI idconv`, `arXiv`, `Crossref`) and `0B` verification gates, manages GPU onboarding, PostgreSQL (`clover_atlas`), and live UI sync, and shares concise check-ins after every cycle. |
| **2. Reviewer** | **`Claude Opus 5.5`** | Rigorous independent second set of eyes at constant `O(1)` cost. Debates upfront plans with the Lead and reviews verbatim outputs on Pilot-1, Pilot-10, and live streaming waves; every subtle edge case caught is immediately codified by the Lead into a permanent deterministic `0B` gate. |
| **3. Architect** | **`Human Architect`** | Sets vision, simplicity rules, and product truth; reviews live previews after each short cycle; catches UX/framing issues on Pilot-1 and Pilot-10 before scaling; decides when to recruit or release hardware. **Always in the loop.** |
| **4. Engineers** | **`Qwen4-35B-A3B-HG4-16R-OP` (The Workhorse Gems)** | `1` independent `Qwen4-HG4` server per `24 GB` RTX 3090 (`:8791..:8794`) running natively in Clover's C11 + CUDA `HG` engine (`libqwen4_35b_hg4_engine.so` + `libhg_cuda_accel.so`), clubbing concurrent requests at `$0` marginal token cost. |
| **5. Specialist** | **Recruited Strictly for Their Craft & Window** | Hired only for the hour their specific expertise is needed, saved in `HG` to Hugging Face, then released so core GPUs stay unburdened:<br>• **Visual Specialist:** `Tongyi-MAI/Z-Image-Turbo` (`Apache-2.0`) + `CLIP` scrubber — **`~1.2s / image` across 4 GPUs**, completing ~3,000 bespoke sunlit visuals effortlessly.<br>• **Other Domain Specialists (Image Edit/Video/Audio/Provers):** Loaded on demand for their dedicated phase only. |

---

## 2. Why the Turtle Always Wins the Race — Delivery Speed Through Steady Clover Cycles (`1 → 10 → Full Scale`)

Cost savings are only half the advantage — **the biggest win is how fast real work ships when you don't blindly jump into a problem.** Teams that rush straight into launching 20 agents on Day 1 stall out for days fixing broken assumptions, rate limits, and synchronized wave bottlenecks. Clover Cycles start slow, stay consistent on the goal, and finish `7×–9×` faster in wall-clock time (`~71 minutes` at `40.3 papers/min` + `~60 minutes` for `~3,000` `Z-Image-Turbo` visuals vs. `7.5–11+ hours` or days on frontier multi-agents):

### Stage 1 — Single-Item Pilot (`N = 1`, Architect + Lead)
- Pick **one real representative item** (e.g. `Paracetamol` across 416 clinical trials).
- Build the end-to-end UX and content live in the browser (`320px` phone through `1280px+` desktop, Clover light parchment theme `#faf8f2`, `robo_clover.png`).
- Iterate directly with the **Architect** until every word, link alignment, button placement, and chart feels right.

### Stage 2 — Cross-Stream Pilot (`N = 10`, All 4 Roles)
- Run **10 diverse items** (1 per stream) through the actual `Qwen4-35B-A3B-HG4` GPU engineers and submit verbatim outputs to **Opus 5.5**.
- Record the **Clover Growth Triad** in PostgreSQL (`attempted`, `what_worked`, `what_did_not_work`).
- Convert every real failure mode discovered by Opus into **deterministic `0B` Python checks** inside the worker loop *before* full rollout.

### Stage 3 — Continuous Non-Batched River (`Full Scale`, Zero Wave Barriers)
- **No Batch Waves:** Each GPU runs `4` independent async fibers (`16` items in flight per `4× RTX 3090` node). A fast item finishing in `11s` immediately pulls the next item without waiting on a complex item taking `28s`.
- **Elastic Hot-Onboarding (`< 3 Minutes` from Blank Container to Solving):**
  - Additional `$0.80–$1.20/hr` `4× RTX 3090` nodes can be added mid-run with **zero restart** of existing nodes:
    1. Compile C11 + CUDA `sm_86` `HG` engine (`~38s`).
    2. Pull `27.7 GiB` `Qwen4-35B-A3B-HG4-16R-OP` via `HF_XET_HIGH_PERFORMANCE=1` (`~127s`).
    3. Boot 4 separate GPU engineers on `:8791..:8794` (`~7s`).
  - **Zero-Collision Meet-in-the-Middle Queue:** Node 1 traverses `#1 → #N` forward while Node 2 traverses `#N → #1` backward, exchanging `peer_done.txt` on every PostgreSQL sync so `0` items are ever processed twice.
- **Continuous Architect Updates:** Sync completed items into PostgreSQL (`clover_atlas`) and the live UI every ~2–3 minutes, sharing live throughput (`tok/s`, `items/min`, `0B pass/retry counts`) with the Architect.

---

## 3. Why Clover Economics Beats Frontier Token Metering (`$0` Marginal Cost Per Million Tokens)

Frontier APIs charge **per token** (`$/1M prefill` + `$/1M decode`), which penalizes deep reading, verification passes, and iterative Turtle cycles — every extra check raises the bill. Clover flips the physics and economics completely:

1. **`$0.00` Marginal Cost Per Million Tokens (Prefill & Decode Included):**
   - You rent raw GPU wall-clock (`$0.80 – $1.20 / hr` for `4× RTX 3090` = `96 GiB` VRAM, `$0/hr` the moment you destroy it). Whether your engineers read `5 million` or `50 million` tokens in that hour, **every additional million prefill or decode tokens costs `$0.00` extra**.
2. **Prefill / Prompt Inference Is Even Faster (`Thousands of tok/s` + `33×` Byte-Stable System Prefix Cache):**
   - Feeding full primary paper texts, ground-truth tables, and `0B` repair feedback costs zero extra money, and Clover's byte-stable system prefix cache reuses the shared system instructions across every call with near-zero prefill latency.
3. **Every Single `24 GB` GPU Acts Like Its Own Multi-Slot Server Under Request Clubbing:**
   - Because `Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP` (`17.88 GiB` VRAM + `0-VRAM` mmap `PLE`) leaves generous KV headroom on a single consumer `24 GB` RTX 3090, `libqwen4_35b_hg4_engine.so` + `libhg_cuda_accel.so` clubs concurrent requests (`up to 32 slots/GPU`) into batched CUDA matrix waves — turning **each individual GPU into an independent high-throughput server** (`4 GPUs = 4 independent servers` inside one `$1/hr` box).

| Dimension | Clover On-Demand GPU Team (`4× RTX 3090`) | Frontier Lab APIs / Seat Subscriptions |
|---|---|---|
| **Marginal Cost per `1M` Tokens (Prefill or Decode)** | **`$0.00` (`0` extra cost — unlimited tokens inside rented hour)** | `$3–$15 / 1M` input + `$15–$75 / 1M` output tokens |
| **Cost of Extra Turtle Repair / Verification Cycles** | **`$0.00` per token** (encourages strict verification) | Linearly multiplies your API bill |
| **Prefill / Inference Speed** | **Thousands of `tok/s` + `33×` system prefix cache** | Network + queue latency + per-input-token billing |
| **Architecture per GPU** | **Each `24 GB` GPU = 1 independent multi-slot server** (clubbed CUDA waves) | Rate-limited shared multi-tenant endpoints |
| **Base Hardware Lease** | **`$0.80 – $1.20 / hr`** on demand (`$0/hr` when stopped/destroyed) | `$200+/mo` recurring seats + usage overages |

### Audited Full-Team Ledger on the `2,842`-Paper Science Atlas Run (`GPUs + Carbon + Opus 5.5`)

Honest accounting must include **every** member of the Clover Team — not just the rented GPUs, but also **Carbon (Lead)** and **Opus 5.5 (Gatekeeper)** credits measured directly from `assistant_usage_events`:

| Team Member | Role & Workload on This Project | Measured Tokens / Steps | Credit Multiplier / Cost |
|---|---|---|---|
| **`Qwen4-35B-A3B-HG4` (`3 × 4×RTX 3090` = 12 GPUs)** | **Bulk Production (`2,842` full articles, `~4,005` calls incl. `0B` retries)** | `~7.09M` prefill + `~4.34M` decode = **`~11.43M` tokens** (`~964 decode tok/s`) | **`$0.00` token credits** · **`~$3.20` total GPU lease** |
| **`Carbon` (`gemini-4-carbon`, `1×` rate)** | **Lead:** Pilot-1 UI, Pilot-10 orchestration, `0B` verifier code, 3-node onboarding & PostgreSQL sync | `33` user turns (`219` agent steps; `98.1M` input w/ `87%` cache hit, `368K` out) | **`33` user-turn credits (`~$1.32` @ `$0.04`)** *(or `219` step units = `$8.76`)* |
| **`Claude Opus 5.5` (`15×` rate)** | **Gatekeeper:** `4` targeted quality-gate audits (`34` sampled papers across Pilot-10 & Waves 1–2) | `4` review runs (`40` internal tool steps; `2.86M` input w/ `77%` cache hit, `47.9K` out) | **`4 × 15 = 60` invocation credits (`~$2.40`)** *(or `600` step units = `$24.00` — note: pre-packing review bundles into 1 file cuts Opus tool steps `5×`!)* |
| *(Discarded early mistake)* | *(5 cancelled subagent clones before team correction)* | *(`51` subagent steps — lesson learned: never spawn subagent clones!)* | *(`51` step units = `~$2.04`)* |
| **TRUE CLOVER FULL-TEAM TOTAL** | **Complete UI + 10-Stream Pilot + All `2,842` Verified Articles** | **`~11.43M` GPU tokens + Lead & Gatekeeper oversight** | **`~$7 – $36` all-in** *(vs. **`$430 – $1,200+`** or **`420,000+` Opus credit units** if all `2,842` papers ran through Frontier multi-agents!)* |

Notice the scaling law in that table: **Carbon + Opus credits are $O(1)$ constant** (spent once on Pilot-1, Pilot-10, and small spot-samples), while **100% of the $O(N)$ volume (`2,842` $\to$ `28,000` papers) runs on `Qwen4-HG4` GPUs at `$0.00` per million tokens.**

### Full End-to-End Atlas Journey (`11,416` Screened $\to$ `2,842` Solved Across `6` Rented `4× RTX 3090` Servers = `24` Engineers, Plus What Didn't Work)

Today's instrumented table above reflects the final `2,842`-article rewrite pass (`12` engineers on `3` nodes), while the complete Atlas journey followed Clover Cycles across four real stages — **including an approach that did not work (`don't judge, understand`)**:

1. **Elastic On-Demand GPU Scaling (`1 → 6 → 0`, Today `1 → 3 → 0` — Never Renting 6 Servers Up Front):**
   - Day 1 started on **1** rented `4× RTX 3090` server (`4` engineers), observed real throughput, added servers **on demand up to `6` (`24` engineers)** strictly for the `11,416`-paper screening peak, and immediately released all `6` back to **`0` servers (`$0/hr`)**.
   - Today's `2,842`-article rewrite likewise started on **1** server (`4` engineers), rented **+2** extra servers mid-run (**3** total = `12` engineers) based on observed queue need, and released all `3` back to **`0` (`$0/hr`)** the minute the work finished.
2. **Dedicated Image Specialist (`Z-Image-Turbo`, `~3,000` Visuals at `~1.2s / image`):**
   - Loaded strictly for the visual phase (`2,882` final `.webp` illustrations), completing ~3,000 images effortlessly in ~1 hour of GPU wall-clock before unloading.
3. **The Unaccepted Story-Writer Pass (`Clover Growth Without Judgment`):**
   - We recruited a context story writer role to frame papers as everyday narrative stories (`14` circle stories). Looking honestly at the result, **stories didn't work** — fictional framing got in the way of real discovery. Under Clover Framework, unaccepted work is understood rather than judged: it taught us to present **actual research paper content simplified without bias**, paired with data graphs and primary links.
4. **Direct 1-to-1 Same-Token Cost Comparison (`~78M` Total Tokens = `11.43M` Today + `~66M` Yesterday, Plus `~3,000` Images):**
   - Comparing the **exact same `~78M` tokens (`~50M` input + `~28M` output) and `3,000` images** with zero inflated token assumptions:
     - **Clover Team All-In:** **`~$21–$28` total GPU rent** across all `6` rented `4×3090` nodes (`$0` token & `$0` per-image fee) + `O(1)` Carbon/Opus oversight credits = **`~$33 – $76` all-in**.
     - **Mid-Tier Frontier API (`$3/$15` per 1M + `$0.04/img`):** **`~$680`** on the exact same `~78M` tokens + `3,000` images (`~$86` for today's `11.43M` pass alone).
     - **Flagship Frontier API (`$15/$75` per 1M + `$0.06/img`):** **`~$2,980`** on the exact same `~78M` tokens + `3,000` images (`~$432` for today's `11.43M` pass alone).

---

## 4. Quick-Start Commands for Future Projects / Contributors

```bash
# 1. Boot 4 separate Qwen4-35B-A3B-HG4 engineers on any rented 4x RTX 3090 ($0.80-$1.20/hr)
git clone --depth 1 https://github.com/santhoshsathish94/clover-framework.git /workspace/clover-framework
python /workspace/clover-framework/clover-ai-system/src/tools/clover_hg_serve.py --model qwen4-35b-a3b --gpus 0,1,2,3 --build-only
HF_XET_HIGH_PERFORMANCE=1 python -c "from huggingface_hub import snapshot_download; snapshot_download('Santhoshsathish94/Qwen4-35B-A3B-HG4-16R-OP', local_dir='/workspace/hg-cache/qwen4-35b-a3b', max_workers=8)"

for idx in 0 1 2 3; do
  port=$((8791 + idx))
  CUDA_VISIBLE_DEVICES=$idx nohup python /workspace/clover-framework/clover-ai-system/src/tools/clover_hg_serve.py \
    --model qwen4-35b-a3b --gpus 0 --host 127.0.0.1 --port $port --no-console > /workspace/eng_${idx}.log 2>&1 < /dev/null &
done

# 2. Add or verify a single research paper locally with all 7 deterministic 0B gates
python add_paper_to_atlas.py --self-test
python add_paper_to_atlas.py --id PMC11446842 --stream neuroscience --endpoint http://127.0.0.1:8791/v1/chat/completions
```
