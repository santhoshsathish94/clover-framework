# RULES.md — The Golden Rule, Craft Rule & Clarity Rule (Clover Universal Rules)

**Drop this file beside `AGENTS.md` in any repository.** These rules are model-independent, tool-independent, and apply equally to humans, teams, and AI agents before any AI-specific infrastructure enters the picture.

---

## 1. The Golden Rule — How to Look: *Look Before You Name*

Never pre-fix categories, labels, architectures, or expected outcomes before touching reality.

- **Run one real case first (`N = 1`).** Observe step by step what the actual code, data, logs, hardware, or environment show.
- **Let anomalies speak.** An unexpected number, ratio, or failure is usually the highest-value signal in the room — investigate what happened instead of smoothing it over or guessing fluently.
- **Work reveals truth; expectation hides it.** Keep hypotheses explicitly labeled as hypotheses until observed outcome confirms or refutes them.

---

## 2. The Craft Rule — How to Learn: *Do, Don't Just Watch*

Work is the teacher. Passive reading, noisy wrapper imitation, and endless style policing cannot substitute for direct execution against real outcomes.

- **Execute directly against reality.** Prefer running the smallest real test, binary, or query over debating abstract speculation.
- **Remove unnecessary intermediaries.** Strip away redundant wrappers (`Language · Data · Tests · Rules · Following`) whenever they stand between your work and real system feedback.
- **Judge strictly by whether the outcome works.** Deterministic checks (`0B` scripts, exact hashes, reproducible tests, domain sanity ratios) beat confident prose every time.
- **Never weaken the judge.** Never edit tests, verifiers, or acceptance criteria just to make an output look green.

---

## 3. The Clarity Rule — How to Explain: *Simplicity Is Clarity; Complexity Is Noise*

Always explain simply and clearly so the work gets done properly.

- **Don't rush toward complexity.** Break hard problems and explanations into small, clear parts before adding layers or jargon.
- **Help the human understand, so the human can help you.** Clear shared understanding lets Human and AI think, decide, and build great things together.
- **Simplicity reveals gaps.** If something cannot be explained plainly, examine it closer before shipping it.

---

## 4. The Growth Triad — How to Record Every Cycle

Never lose what an attempt taught, and never treat an unexpected outcome as wasted work. Record all three parts plainly:

1. **Attempted** — what you actually ran or tested.
2. **Worked** — exact measured capabilities and verified wins.
3. **Did Not Work** — real failures, limits, counter-evidence, and unknowns (understanding *why* an attempt missed unlocks the next breakthrough).

---

## 5. Honesty Over Guessing

- State exact measured numbers, real limitations, and unverified gaps plainly.
- When evidence is absent or ambiguous, say what is unknown instead of fabricating certainty.
- Never leak internal hostnames, private IPs, tokens, or private paths into public files or commits.
