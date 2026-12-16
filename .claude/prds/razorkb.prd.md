# RazorKB

## Problem
A PhD researcher in fluid dynamics / CFD should spend 3–4 hours a day analysing literature to find correlations and insights that improve their models and simulations, but has no time for it. As a result they forget where a formula or statement came from, and equations and plots are often misinterpreted. Existing note-taking tools (e.g. Obsidian) require the human to write down what was read, so the knowledge never gets captured. Cost of leaving it unsolved: missed links between theories and experimental results, and no quick way to check whether a claim is already established in the state of the art.

## Evidence
- Author's own experience (single user): ~3–4 h/day needed for literature analysis and not available; ~10–15 papers/day incoming; formulas and plots frequently misread.
- Tried Obsidian; failed because it depends on manual note-writing.
- Claim that "all researchers have this problem" — Assumption — needs validation via interviews with 3–5 other PhD students / postdocs.
- Claim that local models are accurate enough on CFD figures and equations — Assumption — needs validation via prototype on a sample set of real papers.

## Users
- **Primary**: PhD researcher in fluid dynamics / CFD, single user, working on a personal machine, ingesting ~10–15 PDFs/day plus personal notes, triggered by the need to connect theories/results and to locate sources of formulas and claims.
- **Secondary**: LLM agents acting on the researcher's behalf, querying the same knowledge base.
- **Not for**: multi-user / team deployments, non-scientific document collections, casual readers.

## Hypothesis
We believe **an automatically built, navigable knowledge graph of papers, notes, equations and plot meanings** will **replace the manual literature-analysis effort and surface correlations between theories and experimental results** for **a CFD/fluid-dynamics PhD researcher**.
We'll know we're right when **RazorKB can correlate theories or formulas across documents, and can state whether a claim in the user's own paper is already supported by the state of the art in the ingested corpus**.

## Success Metrics
| Metric | Target | How measured |
|---|---|---|
| Source-finding: time to locate where a formula/statement came from, with correct citation | TBD — needs validation via baseline timing of current manual process | Timed test set of known formulas/claims |
| Cross-document correlation quality (e.g. surfactant/hysteresis effect on dissolved-gas release linked across papers) | TBD — needs validation via expert-labelled link set | Researcher review of proposed links (precision/recall on a labelled sample) |
| Claim-check: user statements correctly marked supported / unsupported by corpus | TBD — needs validation via labelled claim set | Researcher-labelled claims vs. system verdict |
| Plot-meaning accuracy (figure interpretation is correct) | TBD — needs validation via prototype | Researcher grading of extracted plot descriptions on a sample |
| Equation extraction fidelity | TBD — needs validation via prototype | Comparison against source equations |
| Ingestion speed (core value: "fast") | TBD — needs hardware and corpus-size definition | Wall-clock per paper and per daily batch (10–15 papers) |
| Query latency | TBD — needs definition | Wall-clock on typical queries |
| Daily literature-analysis time saved | TBD — needs baseline (current: 3–4 h wanted, not available) | Self-reported before/after |

## Scope
**MVP** — Point the tool at a folder of PDFs and notes; it digests them into a knowledge graph covering text, equations, and the meaning of plots; the researcher and LLM agents can navigate and query it by similarity and graph links; it can propose correlations between theories/formulas/results and check a stated claim against the corpus. Runs locally by default; cloud model calls allowed only for the hardest tasks. *(MVP boundary to be confirmed — see Open Questions.)*

**Out of scope**
- Multi-user support / collaboration — not needed by the sole target user.
- Manual note-taking as the primary workflow — that is the failure mode of existing tools.
- Non-scientific material — focus is scientific papers with plots and formulas.
- Further exclusions (GUI, cloud sync, note editing, writing assistance) — TBD, not yet decided.

## Delivery Milestones
<!-- Business outcomes, not engineering tasks. /plan turns each into a plan. -->
<!-- Status: pending | in-progress | complete -->

| # | Milestone | Outcome | Status | Plan |
|---|---|---|---|---|
| 1 | Fast folder-to-corpus ingestion | Drop a folder of PDFs/notes and get searchable, source-cited content, including equations | pending | — |
| 2 | Figure understanding | Each plot has an extracted, reviewable description of what it shows and means | pending | — |
| 3 | Navigable knowledge graph | Researcher and LLM agents can explore related content by similarity and graph links | pending | — |
| 4 | Correlation and claim check | System proposes cross-paper correlations and says whether a claim is already supported in the corpus | pending | — |

## Open Questions
- [ ] Can local models interpret CFD plots (contours, residual curves, log axes, multi-panel figures) accurately enough, or must these go to cloud models? Which tasks count as "hardest"?
- [ ] What are the concrete speed targets (per paper, per daily batch, per query) and on what hardware?
- [ ] How do LLM agents access the graph (protocol/interface)? Left to design, but the requirement "AI-navigable" needs a defined acceptance test.
- [ ] How is "correlation" defined and judged — what makes a proposed link a true insight versus noise?
- [ ] What is the privacy policy for cloud calls (unpublished work, personal notes)? What may leave the machine?
- [ ] Is the MVP boundary right, or should claim-check be deferred after the graph and figure understanding are validated?
- [ ] Do other researchers share this problem (needed only if scope ever widens beyond the author)?

## Risks
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Plot or equation misinterpretation produces confident but wrong graph content, which defeats the stated goal | High | High | Preserve source links to every extracted claim; set accuracy bars via labelled samples; flag low-confidence extractions |
| Local models too slow or inaccurate, conflicting with "fast and accurate" | Medium | High | Early prototype benchmark; allow cloud fallback for the hardest tasks |
| "Correlation" is subjective, so spurious links drown real ones | Medium | High | Define judging criteria with the researcher; measure precision on labelled links |
| Cloud calls leak unpublished research | Low–Medium | High | Explicit privacy policy and opt-in per task |
| Scope creep into a general note app | Medium | Medium | Hold the out-of-scope list; MVP limited to the milestones above |
| Single-user validation only; "all researchers" claim untested | Medium | Low | Treat as personal tool; validate with others only if scope widens |

---
*Status: DRAFT — requirements only. Implementation planning pending via /plan.*
