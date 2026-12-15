# Docs

The framework in full, and the material for putting it to work.

Browse by purpose: [framework](framework/README.md), [practical guides](guides/README.md),
[governance and responsibility](governance/README.md), [reference](reference/README.md).

The system is the reality, and the actors in it are the human and AI. The system cycle they run is **Context → Direction →
Execution → Outcome → Growth**. Growth is the fifth stage of that cycle.

The numbers are reading order rather than a map of the five stages. Context and Outcome have a
document to themselves because there is more to say about them than fits in one section; Direction,
Execution and Growth are covered in [the framework](framework/04-framework.md) alongside the other two.

**There is no `06`.** It held a short piece on agent orchestration that restated two of the
principles without adding to them, so it was removed. The later files kept their numbers rather than
shifting up, because renumbering would break every link that already points at them.

## The framework

| | |
|---|---|
| [01 · The problem](framework/01-problem.md) | What the framework exists to fix |
| [02 · Philosophy](framework/02-philosophy.md) | The thinking underneath the five stages |
| [03 · Principles](framework/03-principles.md) | What makes each stage hold up on real work |
| [04 · The framework](framework/04-framework.md) | Every stage, and the arc from three leaves to five |
| [05 · Context](framework/05-context-engineering.md) | The first stage: what has to be known about reality before anything acts |
| [07 · Outcome](framework/07-outcome.md) | The fourth stage: whether the environment confirms the outcome |
| [08 · Governance](governance/08-governance.md) | Ownership, access and attribution as the cycle scales |
| [09 · Adoption](guides/09-adoption.md) | How a team gets there, and how it stalls |
| [10 · Roadmap](guides/10-roadmap.md) | Where it is going, held loosely |
| [11 · Agent operating specification](framework/11-agent-operating-specification.md) | Complete 22-chapter specification on authority, Dharma, discernment, refusal, and boundaries |

## Putting it to work

| | |
|---|---|
| [The orchestration environment](guides/orchestration-environment.md) | What has to be in place before any of it runs |
| [Reference implementations](guides/reference-implementations.md) | Four patterns, three of them built and used against real organizational data |
| [How AI fails](guides/how-ai-fails.md) | The failures specific to working this way, and which stage catches each |
| [Practices and field lessons](guides/field-practices.md) | What running this on high-stakes work actually taught |

## An ask beyond the framework

| | |
|---|---|
| [Responsibility cannot be optional](governance/responsibility-cannot-be-optional.md) | What the evidence shows about who is answerable for what a model does, and what we are asking of the companies building them |
| [Why responsibility for AI was sidelined](governance/evidence/why-responsibility-was-sidelined.md) | The master claim behind the site's closing section: the risks were known and flagged, and responsibility lost to the pursuit of dominance |
| [AI responsibility evidence](governance/evidence/README.md) | Nine sourced papers, including why known incidents still fail to become binding accountability |

## Reference & Applied Material

| | |
|---|---|
| [Repository organization](repository-organization.md) | Document roles, reader paths, migration map, and maintenance checks |
| [Case studies](case-studies/README.md) | Observed outcomes from real production migrations and incident remediations |
| [Examples](examples/README.md) | End-to-end walkthrough scenarios (`production-exception-remediation`) |
| [Templates](templates/README.md) | Reusable orchestration brief template (`orchestration-brief.md`) |
| [Runtime enforcement](runtime-enforcement/README.md) | Executable container write-guard verification policy (`write_guard.py`) |
| [Runtime context & ledgers](runtime-context/README.md) | Engine architecture, 11 foundational paper studies, and hardware data-movement ledgers |
| [Clover AI v4 release](reference/release-v4.md) | Seven-layer Clover AI v4 architecture and multi-domain benchmark summary |
| [Research index](../research/README.md) | Proposals, hypotheses and measured investigations, separate from framework guidance |
| [Glossary](reference/glossary.md) | Plain-language definitions for every term used here |
| [The name and the mark](reference/clover-origin.md) | Why a clover, why accountability had to come back, and the canonical rules |

Outside this directory: [`AGENTS.md`](../AGENTS.md) is the whole way of working as instructions for
an agent, and [`QUICKSTART.md`](../QUICKSTART.md) runs a first cycle by hand.
