# Glossary

Plain-language definitions for the terms used across this framework. If a term here is not clear,
that is a bug in the writing — [tell us](../../CONTRIBUTING.md).

## Clover and the five stages

| Term | What it means here |
|---|---|
| **Clover** | This framework. Clover is a way of working with System, Human, and AI to produce meaningful outcomes through real Context, human Direction, delegated Execution, validated Outcome, and the Growth each cycle carries into the next. See [the framework](../framework/04-framework.md). |
| **System** | The reality the work happens in. Outcomes are the changes that get applied to it. |
| **Actors** | The two participants in any cycle — the **human**, who holds Direction and accountability, and **AI**, which supplies capability and execution. They work inside the **system**, which is the reality the outcome has to exist in. |
| **System cycle** | The five stages the actors run — **Context → Direction → Execution → Outcome → Growth**. |
| **Stage** | One part of the system cycle. Each stage has one job. There are five. |
| **Accountability** | Being answerable for the outcome afterward. It cannot sit with AI, which can perform work and report on it but cannot carry the consequence. When execution moved to AI, accountability tended to move out of scope with it. Clover establishes it back in the system, on the human actor who can truly take up the role. |
| **Leaf** | A leaf of the clover mark. The picture has five. In the documents the parts of the cycle are called stages; the fifth leaf represents Growth. |
| **The common clover** | Three leaves: Direction, Execution, Outcome. A common way of working where context is mostly what a human provides. |
| **The lucky clover** | Four leaves. Context arrives from System reality and comes first, changing what the other three are worth. |
| **The growth clover** | Five leaves. Growth is the fifth stage: preserve what the cycle taught and promote what has held. |
| **Context** | What the work reasons from, and where the cycle starts. It may be an existing system or the reality already established while a system is being built: data, behavior, history, constraints, evidence, and previous cycles. |
| **Direction** | Where human purpose and accountability enter the system. Humans choose what matters, the desired outcome, priorities, constraints, boundaries, and what must not happen. AI can be capable enough to suggest directions, but humans should always have the authority to decide what to pursue. |
| **Execution** | Where the outcome is pursued by working with the system, using the Direction decided and the Context available. AI determines and carries out how the work should happen, and the system's boundaries bind both actors — neither the human nor AI may violate them. |
| **Outcome** | What actually happened, as the real system shows it. It is both the failure and the success; an unfavorable Outcome is still an Outcome. A closed task, a passing build, or a confident report sits outside this on its own. |
| **Growth** | The fifth stage of the system cycle. Whatever the Outcome taught, at any size, carried back into Context. One wrong answer, understood and written down, counts; no repetition and no scale are required. A system that does not retrospect its growth will not produce better outcomes. What accumulates over time can sit with humans, AI systems, the systems being worked on, teams and organizations. What frontier AI providers do with volumes of interaction data is a larger and separate question — see [the hypothesis layer](../../research/ai-future/README.md). |
| **The fifth leaf** | Growth, drawn as the fifth leaf of the mark. The leaf also carries the unknown boundary of how far capability and learning may develop. |
| **The Golden Rule (*Look Before You Name*)** | Second of the three general pillars (*How to Look*): observe reality step by step as it actually is before locking categories, labels, or expected outcomes. Work reveals truth; expectation hides it. |
| **The Craft Rule (*Do, Don't Just Watch*)** | Third of the three general pillars (*How to Learn*): work is the teacher. Passive watching, hand-fed answers, and human style policing only show the surface; active execution against real outcomes builds real capability. |
| **Three General Pillars** | The three universal rules in [`AGENTS.md`](../../AGENTS.md) placed upstream of any AI model or hardware: **1. Clover Framework** (*How to Work*: `Context → Direction → Execution → Outcome → Growth`), **2. The Golden Rule** (*How to Look*: *Look Before You Name*), and **3. The Craft Rule** (*How to Learn*: *Do, Don't Just Watch*). |
| **Growth Triad** | Recording all three parts of every cycle — **what was attempted**, **what worked**, and **what did not work** — rather than keeping pass-only survivorship logs. Understanding why an attempt missed is what unlocks the next cycle. |
| **Four Operating States** | The four explicit choices an AI agent makes at every decision point under `AGENTS.md`: **Proceed** (Context and Direction are verified safe), **Ask / Clarify (`STOP_AND_ASK`)** (Direction, scope, or risk belongs to the human), **State What Is Unknown** (evidence is absent — say so plainly instead of guessing), and **Refuse** (an action violates safety or non-negotiable system boundaries). |
| **Clover Chain** | The self-bootstrapping five-file sequence (`AGENTS.md` → `Clover-Framework.md` → `Clover-Engine.md` → `Clover-System.md` → `Clover-Team.md`) that an AI agent reads automatically on Turn 1 so workflow rules, compression, system persistence, and team roles work together. |
| **Unobstructed Learning** | Applying the Golden Rule and the Craft Rule by removing the five barriers that hold learning back — **Language** (unnecessary text wrappers), **Data** (polluted examples), **Tests** (human style policing over working outcomes), **Rules** (pre-built feature ceilings), and **Following** (passive imitation instead of doing the work). See [`research/unobstructed-learning/`](../../research/unobstructed-learning/README.md). |

## Engine, System, Team & Research Terms

| Term | What it means here |
|---|---|
| **Memory Wall** | The hardware bottleneck measured in `v3`: during token decoding, processor arithmetic units sit ~`82%` idle (`2.11 FLOP/byte`) waiting for model weights to cross memory wires (`RAM` / `VRAM`). Moving `4×` smaller weights across parallel memory buses beats buying raw compute FLOPs. |
| **Clover Engine (`HG` / `HG4-16R` / `HG8` / `K31H`)** | Clover's calibration-free C11 + CUDA/ROCm compression and inference engine ([`Clover-Engine.md`](../../Clover-Engine.md)). Uses a fast reversible Walsh–Hadamard orthogonal rotation (`FWHT-128`) to spread outlier weight spikes across neighbors before 4-bit (`HG4-16R`), 8-bit (`HG8` for DiT media), or hybrid `HG4`+`HG2` (`K31H` for cold MoE experts) packing — shrinking models ~`4×` (`0.996+` cosine). |
| **Clubbing (Multi-Slot Shared-Weight Execution)** | Grouping up to `32` concurrent requests on a single GPU into one shared weight-read wave (`/v1/chat/completions/batch`) with strict per-slot KV isolation (`clubbed[u] == solo[u]`), multiplying aggregate `tok/s` `5×–10×`. |
| **`0-VRAM` Host-`mmap` `PLE`** | Memory-mapping large sparse per-layer / n-gram embedding tables (such as `9.84 GiB` in `Qwen4-35B`) directly in host RAM with `0 B` GPU VRAM usage so the entire `35B` model fits inside one `24 GB` GPU. |
| **`tsock://` & `cloverd`** | Clover's `43 KB` C11 binary TCP socket wire (`4.20 Bytes/token`, ~`49×` smaller than HTTP JSON SSE) connecting lean decentralized GPU nodes back to a central coordinator. |
| **Clover System (Five System Leaves)** | The five operational pillars wrapped around the stateless `HG` Engine ([`Clover-System.md`](../../Clover-System.md)): **1. Persistence**, **2. Awareness**, **3. Orchestration**, **4. Capabilities**, and **5. Improvise**. |
| **`corrects`-Graph Memory (Belief-Collapse)** | Clover System's Git-backed Markdown memory (`hot_memory_graph.py`) with typed directed edges (`corrects`, `refines`, `supports`, `caused_by`). When a newer verified note `corrects` an earlier mistaken note, retrieval collapses the outdated belief in `< 0.4 ms` while redacting secrets in `0 ms`. |
| **Resource Proprioception** | Live 2-second hardware and process awareness (`body_awareness.py` → `state.json`) across local machines, persistent SSH servers, and rented GPU nodes — tracking GPUs/VRAM, CPUs, RAM, disk, network speed, and live `decode_tok/s`. |
| **Byte-Static Prefix Cache** | Keeping `messages[0]` (system contract and tool schemas) 100% byte-identical across turns and placing changing host/task state on the user-turn header, enabling `0.32 ms` KV prefix restore (`33×` faster prefill). |
| **Walk With Legs (`0B` Deterministic Tools First)** | Running exact zero-parameter deterministic code (`x-cruncher` exact math, full-column CSV/SQL aggregations, AST/compiler checks, `defeasible_rules.py`) in `< 1 ms` at `$0` token cost before spending neural LLM tokens ("hands"). |
| **Out-of-Model Test Guard (`WorkspaceVerificationGuard`)** | Write-locking `tests/**` outside the AI worker's reach via OS read-only mounts, inode checks, or parent SHA-256 manifests, and selecting winners strictly by `verified_pass` rather than majority vote. |
| **Clover Team (Five Customizable Roles)** | Clover's customizable hybrid production line ([`Clover-Team.md`](../../Clover-Team.md)): **1. Lead**, **2. Reviewer** (independent model/human at `O(1)` cost), **3. Architect** (the named human owning Direction and `N = 1` sign-off), **4. Engineers** (`O(N)` clubbed `HG` workers in isolated worktrees), and **5. Specialist** (domain models loaded only for their phase). |
| **Team Player Law** | First behavioral rule of Clover Team: never act as a lone wolf. Align plans with the independent **Reviewer** before coding, keep the **Human Architect** in the loop with concise visual updates, and give each **Engineer** an isolated `git worktree` with scoped `CONTEXT.md` + `TODO.md`. |
| **Turtle Cycles (`N = 1 → N = 10 → Continuous Stream`)** | Second behavioral rule of Clover Team: build, verify, and sign off **1** real item (`N = 1`) before touching scale; run a **10-item pilot (`N = 10`)** to forge `$0` `0B` deterministic gates; then stream continuously (`PostgreSQL FOR UPDATE SKIP LOCKED`, scaling rented GPUs `1 → Peak → 0`). |
| **Perplexity Trap (Cycle 42)** | The `v7` finding where a model trained on raw, wrapper-heavy C repositories hit low `2.15` validation perplexity yet solved **`0 / 6`** standalone compiled C targets, whereas purifying the corpus through freestanding `gcc -Wall -Werror` scored `10.93` perplexity and solved **`6 / 6`**. |
| **Compact Organ & `clover-gates.wasm`** | Task-native `40 KB – 8.95 MB` models trained via Unobstructed Learning and exported as zero-pickle `allow_pickle=False` `.npz` weights or compiled into the freestanding `99 KB` C11 WebAssembly engine (`clover-gates.wasm`, `~200 µs/frame` in browser). |
| **Negative-Scope Ledger** | Pairing every citation or benchmark report with an explicit *"What This Source Does NOT Establish"* statement so headlines do not outrun evidence. |
| **Science Atlas** | Clover's interactive `2,842`-study research workspace across 12 scientific streams, screened from `11,416` candidates using primary-section quantitative extraction, `0B` verifiers, and on-demand `HG` Turtle Cycles. |

## Everything else

| Term | What it means here |
|---|---|
| **Orchestration** | Coordinating people, AI, tools, and context so that work produces an outcome the environment confirms, rather than each part doing its own thing. |
| **Orchestration environment** | The access layer between AI and the current systems an organization uses. Read-only connections to whatever those systems keep — their records, their history, their measurements, the working environments. It is what feeds the Context stage. See [the orchestration environment](../guides/orchestration-environment.md). |
| **MCP server** | The software route into a system: a small service that gives an agent a scoped way to read one of them — a repository, a datasource, a log store, an environment. Read-only, and scoped to what the human driving the work already has access to. Systems that are not software need the same thing by some other means. |
| **Capability** | Anything that can do work: a human, a team, an AI model, an agent, a tool, a system. Capability does not by itself grant authority or accountability. |
| **Intent** | What a human actually wants to achieve. The outcome, and not the task. |
| **Output** | What got produced — a file, a patch, a report. Distinct from the **Outcome**, which is the change in the real world that was wanted. Work can produce output and reach no outcome. |
| **Evidence** | What was actually done to check a claim — an assertion, one manual look, a repeatable test, a before-and-after measurement, or the original signal gone from the real environment. Say which. See [Outcome](../framework/07-outcome.md#how-strong-is-your-evidence). |
| **Experience** | What was learned from one cycle — what was tried, what happened, what the evidence showed. It can become part of the context files beside the work. |
| **Expertise** | A reusable pattern that emerges from several *validated* experiences. One cycle is not expertise. |
| **Ownership** | Within a task or piece of work, the named human accountable for the outcome they direct. Work can be delegated; ownership cannot. This does not transfer accountability for a model, product or deployment away from the organization that builds, releases or operates it. |
| **Agent** | An AI system that can take actions and use tools, rather than only produce text. |
| **Agentic workflow** | A designed loop of agent steps that repeats a known process. Orchestration differs in that it keeps what the outcome taught it. |
| **Autonomy** | In Clover, this refers only to how much of the *path* AI is allowed to determine inside human Direction. It never means ownership of purpose, acceptable risk, priorities, boundaries, or accountability. A more capable model does not create authority over the destination. |
| **Delegated execution** | The amount of operational work a human or organization chooses to have AI perform inside human Direction. It can expand or contract by context and evidence. It does not transfer purpose, acceptable risk, priorities, boundaries, the destination, or accountability to AI. |
| **Telemetry** | The signals a running system emits about itself. In software: logs, metrics, traces, error rates. In any other system: whatever it records about its own operation while it runs. |
| **Blast radius** | How much damage a change could do if it is wrong. A bigger blast radius means more human approval. |
| **Non-production** | Any setting that is not the live system — a copy, a test bench, a rehearsal, and in software local, test and staging. It can still contain sensitive data and is not automatically safe to expose. |
| **Guardrail** | A constraint that keeps work inside safe boundaries: a required approval, a scope limit, a check that must pass. |
| **Boundary** | A limit on the work set by human Direction — scope, approval points, what must not happen. A boundary can be widened or narrowed by the accountable human. |
| **Obligation** | A duty that comes from law, regulation, or an organization's own rules. It sits outside Clover's boundaries, applies to the system and to both actors, and no one inside a cycle can trade it away. Adopting Clover neither satisfies it nor removes it. See [governance](../governance/08-governance.md#the-rules-each-actor-works-inside). |
| **Root cause** | The underlying reason a problem occurs. Distinct from the symptom, and from the workaround that hides it. |
| **Workaround** | Something that stops the pain without fixing the cause. Legitimate for stabilizing an incident, and not a destination. |
| **Thrashing** | Repeated confident attempts at a fix, none of which work. The signal to stop fixing and go back to Context. |
