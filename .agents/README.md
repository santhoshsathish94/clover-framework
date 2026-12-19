# Google Antigravity + Clover Hybrid Team Setup (`O(1)` Frontier + `O(N)` `Qwen4-HG4`)

This `.agents/` directory configures **Google Antigravity** (App & CLI) out of the box to run the five-role **Clover Team** ([`Clover-Team.md`](../Clover-Team.md)) at `< 5%` of pure-frontier token cost:

## 1. Recommended Antigravity Settings (30 Seconds)
1. **Turn Off Surprise Overages:** Open **Settings &rarr; Models** and set **Enable AI credit overages = OFF** (or `/config` &rarr; **Use AI Credits: Off** in CLI) so usage stays strictly inside your 5-hour rolling refresh quota.
2. **Enable `Orchestrator` with `Claude Opus 5.5` Reviewer / Planner:**
   - Open **Settings &rarr; Models &rarr; Orchestrator Settings**:
     - **Orchestrator Model (Planner & Reviewer):** `Claude Opus 5.5` (or `Gemini 4 Carbon` / `Gemini 4 Neon` — switchable per conversation by hovering **Orchestrator** in the model selector).
     - **Executor Model:** `Gemini Helium` or `Gemini 4 Hydrogen`.
   - *Note:* `Claude Opus 5.5` requires a **paid (non-trial)** Google AI Pro (`$19.99/mo`) or Google AI Ultra (`$99.99/mo`) subscription.
3. **Custom Subagents Auto-Loaded from `.agents/agents/`:**
   - `clover-reviewer` (`model: pro`, read-only sandbox): Independent `O(1)` plan, `N = 1`, and `N = 10` pilot reviewer.
   - `clover-hg-engineer` (`model: flash`, `auto` execution): Dispatches `0B` deterministic verifiers and routes heavy `O(N)` generation to `k3` (`$0/hr` CPU) or on-demand `RTX 3090` `Qwen4-35B-A3B-HG4` GPUs (`~$0.20/hr` &rarr; `1M–3.4M` tokens/hr).

## 2. Hiring an On-Demand `RTX 3090` `Qwen4-35B-HG4` Engineer (`~100 tok/s` `MTP`)
```bash
# On the rented 24 GB RTX 3090 GPU instance:
CLOVER_THINK_BUDGET=0 PORT=8081 python3 clover-ai-system/src/tools/clover-freefall/gpu_8080_server.py /dev/shm/qwen4-35b 8081

# On your personal laptop (connects local tools & https://cloverframework.com/demos/ live):
ssh -N -L 127.0.0.1:8080:127.0.0.1:8081 -p <SSH_PORT> root@<GPU_IP>
```
Remember to stop/destroy the rented GPU instance immediately once the `O(N)` queue completes (`1 -> Peak -> 0`).
