# Knowledge Distillation Overview (Iteration 1, knowledge_distillation)

## Scope and corpus quality

This distillation uses the canonical corpus in `knowledge/source_index.json` (60 valid source records with ids; one malformed non-source carryover remains in `knowledge/refs.jsonl` and is treated as a data-quality caveat, not an evidence source). The corpus is broad in recency and domain spread (2022-2026) and includes core agent-method papers, tool-use and orchestration frameworks, benchmark papers, neuro-symbolic and formal-reasoning works, and domain-specific RAG/clinical evaluations.

A central quality constraint from upstream phases remains active: theorem/equation extraction is sparse. In this corpus, only the SymbolicAI seed record (`src_b2199aad751f`) carries an explicit key equation (`\\mathcal{D}(\\mathbb{P}_{gen},\\mathbb{P}_{ref})`), and only three records expose explicit assumptions (`src_b2199aad751f`, `src_2d30e7648342`, `src_182ca0e3292b`). This means downstream derivation and experiment phases must not treat the current extraction as mathematically complete evidence; they must explicitly deepen equation/proof extraction where needed.

## Taxonomy of the literature

### 1) Reasoning and planning control loops

Representative sources: ReAct (`src_0baffed4a75c`), PAL (`src_b7887b2b5ae2`), LLM+P (`src_fab8a7e15294`), Tree of Thoughts (`src_d2c123e2329d`), Graph of Thoughts (`src_3f9105492cf9`), Language Agent Tree Search (`src_a8ab719bfa87`), Self-Discover (`src_2f97a367b96e`), TravelPlanner benchmark (`src_01fdaa0fb2ad`), reasoning surveys (`src_865b0aa37ef4`, `src_932349758ddc`).

Shared idea: LLM behavior improves when generation is wrapped by explicit search, decomposition, or symbolic planning operators instead of one-pass decoding. ReAct couples thought and action; PAL offloads solution execution to interpreters; LLM+P translates language tasks into planning formalism; ToT/GoT/LATS expand inference into multi-branch reasoning with evaluation/selection.

Why this matters to SymbolicAI: this lineage supplies algorithmic templates for compositional graph execution under constraints. It also defines strong baselines for objective/optimization framing: naive direct prompting is not enough.

### 2) Tool-use and orchestration frameworks

Representative sources: Toolformer (`src_e2afe39a9d1b`), Gorilla (`src_11400d800724`), HuggingGPT (`src_57a6127f412a`), AutoGen (`src_7be0501cb1dc`), DSPy (`src_23021c8a5f6c`), m&m’s benchmark (`src_4483461cffa2`), Small LLM tool-learning analysis (`src_82d98f4e68f9`), SymbolicAI (`src_b2199aad751f`), OR-Toolformer (`src_4a4f020dcb77`), tool-learning surveys (`src_a572df70e757`, `src_a9aaad226309`).

Shared idea: reliability improves when tool/API selection and argument construction are treated as first-class modeling targets, often with retrieval over documentation and explicit call formatting. Framework papers claim compositional flexibility but repeatedly surface fragility around API drift, argument grounding, and long workflow execution.

Why this matters to SymbolicAI: SymbolicAI’s semantic-parser framing is aligned with this family, but it must prove robustness under provider/version drift and under heterogeneous solver backends.

### 3) Benchmarking and evaluation infrastructure

Representative sources: AgentBench (`src_1bb96f4eca55`), SWE-bench (`src_e0cb42ccf284`), TravelPlanner (`src_01fdaa0fb2ad`), m&m’s (`src_4483461cffa2`), MedAgentBench preprint and journal forms (`src_139ff817eb0e`, `src_5636f52395f6`), evaluation surveys (`src_2dddcffecec1`, `src_c8044018d572`), ExtensityAI benchmark repo (`src_2d30e7648342`).

Shared idea: benchmark quality depends on environment realism, task diversity, failure taxonomy granularity, and reproducible protocol definitions (baselines, ablations, seeds, model versions). This cluster emphasizes that high aggregate scores can hide brittle behavior under distribution shift or long-horizon dependencies.

Why this matters to SymbolicAI: VERTEX-style trajectory scoring can be valuable, but acceptance hinges on benchmarking rigor: clear comparator matrix, explicit uncertainty and robustness reporting, and CPU-feasible reproducibility traces.

### 4) Neuro-symbolic and formal-verification hybrids

Representative sources: SymbolicAI (`src_b2199aad751f`), NeSyCoCo (`src_db5eb4358891`), neuro-symbolic positioning (`src_69018508daf9`, `src_a2e0d276b567`), theorem-proving refinement (`src_b757186159f8`), logical-reasoning survey (`src_865b0aa37ef4`), OR-Toolformer (`src_4a4f020dcb77`), SymbolicAI codebase (`src_182ca0e3292b`).

Shared idea: symbolic constraints can improve compositional generalization and formal consistency, but practical gains depend on how tightly symbolic modules are coupled to learned components and whether verification loops are operationally affordable.

Why this matters to SymbolicAI: this is the nearest comparator lineage. Novelty cannot be claimed from “using symbolic pieces” alone; novelty must come from concrete operator design, trajectory quality objective, and measurable trade-offs on complex workflows.

### 5) Domain-specific RAG and high-stakes deployment studies

Representative sources: RAG method papers (`src_5e2fa6bd5e8f`, `src_745c8e50b70a`), healthcare systematic reviews and meta-analysis (`src_bf6ff4aab9fe`, `src_d784c0f0951e`), clinical/medical benchmarks (`src_139ff817eb0e`, `src_5636f52395f6`, `src_840da66ba21c`, `src_888b1eb13315`), biomedical agent (`src_5a2ba9a512a5`), ChemGraph workflows (`src_d695132510c4`), clinical prompt tutorial (`src_5b90080b5321`).

Shared idea: retrieval often improves domain performance versus base models, but gains are protocol-sensitive and not equivalent to safety/robustness guarantees. High-stakes domains foreground calibration, transparency, and failure containment over raw task accuracy.

Why this matters to SymbolicAI: if SymbolicAI claims broad workflow advantage, validation should include at least one domain where uncertainty, robustness, and compliance constraints are explicit rather than assumed.

## Comparison across equations, assumptions, and claims

### Equations and objective formulations

The explicit objective-level signal in the current extracted corpus is SymbolicAI’s trajectory-distance expression `\\mathcal{D}(\\mathbb{P}_{gen},\\mathbb{P}_{ref})` from `src_b2199aad751f`, tied to VERTEX-like cross-similarity quality framing. Most comparator records in this extraction do not expose formal equations in structured fields despite algorithmic claims. This creates a direct methodological gap: benchmark and reasoning papers frequently discuss performance improvements but leave objective-function comparability under-specified in current structured extraction.

Implication: downstream `derive_math_methodology` must either (a) recover comparator objectives/proxies from full text and append them into the trace, or (b) explicitly bound claims to empirical, metric-level comparability only.

### Assumption exposure

Only three records expose explicit assumptions in current structured fields:

- `src_b2199aad751f`: LLMs can function as semantic parsers for natural and formal instructions.
- `src_2d30e7648342`: benchmark execution assumes configured model/APIs are available.
- `src_182ca0e3292b`: framework execution assumes backend model/API availability.

The assumption surface is therefore operationally skewed toward dependency availability, not epistemic assumptions (distribution, noise, horizon length, tool reliability) that dominate agent failure in benchmark literature.

Implication: experiment design must add explicit assumption blocks per setting (environment determinism, tool API stability, context-length budgets, fallback policy when tool calls fail) to avoid hidden confounding.

### Claim patterns

Claim-level consensus:

- Reasoning+acting decomposition is useful (`src_0baffed4a75c`, `src_b7887b2b5ae2`, `src_d2c123e2329d`, `src_3f9105492cf9`, `src_a8ab719bfa87`).
- Tool-use requires dedicated grounding/retrieval and API-call discipline (`src_e2afe39a9d1b`, `src_11400d800724`, `src_57a6127f412a`).
- Benchmarking must be multi-environment and failure-aware (`src_1bb96f4eca55`, `src_e0cb42ccf284`, `src_139ff817eb0e`, `src_2dddcffecec1`).
- Domain RAG generally improves over non-retrieval baselines but leaves safety/generalization questions open (`src_d784c0f0951e`, `src_bf6ff4aab9fe`, `src_745c8e50b70a`).

Contradiction pressure points:

- Generality vs specialization: broad frameworks claim transferability (`src_7be0501cb1dc`, `src_23021c8a5f6c`, `src_b2199aad751f`), while domain benchmarks emphasize context-specific tuning and performance variance (`src_139ff817eb0e`, `src_5636f52395f6`, `src_840da66ba21c`).
- Optimized planning claims (`src_fab8a7e15294`, `src_4a4f020dcb77`) conflict with practical API/provider drift and reproducibility limits reported in code artifacts (`src_2d30e7648342`, `src_182ca0e3292b`).
- Reasoning surveys (`src_865b0aa37ef4`) continue to frame rigorous logic as unresolved despite strong recent “reasoning model” narratives.

## Consensus map (what is stable enough to reuse)

1. Tool-free prompting is not a sufficient baseline for advanced workflows; strong lineages use tools, search, or planners.
2. Benchmarks with interactive environments and explicit failure taxonomies are more informative than static, single-shot QA.
3. Retrieval augmentation frequently improves knowledge-intensive performance, especially in specialized domains.
4. Reproducibility requires explicit reporting of model/provider versions, prompts, and runtime constraints.
5. Robustness and uncertainty reporting are first-class evaluation targets, not optional appendix items.

These consensus items are strong enough to serve as hard guardrails in experiment design and writing phases.

## Contradiction map (what remains unresolved)

1. Framework-level compositionality claims are not yet consistently matched by benchmark protocols that isolate which operator actually drives gains.
2. Claims of planning optimality in specific settings do not transfer cleanly to noisy tool ecosystems with API drift.
3. Survey-level conclusions often aggregate heterogeneous datasets/protocols, making direct cross-paper numeric comparison fragile.
4. Domain RAG performance gains are positive but do not resolve uncertainty calibration and error-critical failure costs.

Blocking vs extendable:

- Blocking for this pipeline: missing protocol-level ablations and weak equation/theorem extraction (already flagged upstream).
- Extendable: broader theoretical unification across reasoning paradigms can proceed iteratively if empirical protocol rigor is established first.

## Novelty boundaries for the downstream paper

### Established facts (defensible now)

- Agent performance improves with structured control loops and tool integration versus plain prompting.
- Benchmark realism and failure-mode granularity materially influence conclusions.
- RAG often boosts knowledge-intensive task metrics in domain settings.
- Symbolic/neuro-symbolic coupling is a credible route for compositional reasoning improvement.

### Contested or weakly grounded facts

- “General-purpose” superiority claims across all domains and environments.
- Strong reasoning capability claims without explicit logical-validity auditing.
- Cross-benchmark comparability when protocols and acceptance criteria differ.
- Claims of robustness without uncertainty-aware reporting and stress tests.

### Open contribution space (defensible if executed)

- A source-grounded objective that unifies trajectory quality (VERTEX-like) with explicit robustness/uncertainty terms and is benchmarked against strong planner, search, and tool-use baselines.
- A protocol-complete benchmark matrix for SymbolicAI workflows under CPU-only reproducibility constraints.
- An ablation suite that isolates contributions of compositional operators, solver routing, and retrieval augmentation.
- A failure-atlas linking error classes to operator/assumption violations, not just aggregate score drops.

## Reusable notation and regime seeds

Given sparse extracted equations, downstream phases should explicitly standardize notation early:

- Workflow graph: `G=(V,E)` where nodes are operator applications and edges are typed artifact flows.
- Task/query distribution: `x ~ P_task`; reference trajectory distribution `P_ref`; generated distribution `P_gen`.
- Trajectory quality objective seed from SymbolicAI: `D(P_gen, P_ref)` interpreted as a cross-similarity distance (extend with calibration terms).
- Tool policy: `pi_tool(a_t | s_t)` with API argument validity indicator `I_valid`.
- Solver router: `r(v_t) in {LLM, symbolic, classical, differentiable}` with route cost `c_route`.
- Robustness score: `R = E_s [ metric(s) ]` over stress scenarios `s`; uncertainty `U` from confidence/consistency proxies.

Failure regions to preserve in later phases:

- Context loss from chunking (`src_b2199aad751f`).
- API/provider drift sensitivity (`src_2d30e7648342`, `src_182ca0e3292b`).
- Long-horizon reasoning/decision failures (`src_1bb96f4eca55`).
- Domain hallucination and transparency deficits in healthcare RAG (`src_bf6ff4aab9fe`).

## Candidate problem settings and open questions

### Candidate setting A: objective-grounded workflow orchestration

Problem: Under CPU-only constraints, can SymbolicAI-style compositional routing improve trajectory quality and robustness over ReAct/ToT/Toolformer lineages?

Comparators: `src_0baffed4a75c`, `src_d2c123e2329d`, `src_e2afe39a9d1b`, `src_a8ab719bfa87`, `src_4a4f020dcb77`.

Key assumptions: stable tool interfaces, reproducible prompts, bounded context windows.

Validation artifact needed: experiment matrix with ablations + trajectory diagnostics (`validation_simulation`).

Most plausible failure mode: gains collapse when provider/version drift changes tool behavior.

### Candidate setting B: benchmark protocol rigor for VERTEX-style scoring

Problem: Does VERTEX-style trajectory scoring produce conclusions consistent with task-success and failure-taxonomy metrics on AgentBench/SWE-bench-like tasks?

Comparators: `src_1bb96f4eca55`, `src_e0cb42ccf284`, `src_4483461cffa2`, `src_2d30e7648342`.

Validation artifact needed: correlation and disagreement analysis between VERTEX and benchmark-native metrics.

Failure mode: metric misalignment (high trajectory similarity but low task completion).

### Candidate setting C: domain transfer under uncertainty

Problem: Can SymbolicAI operators retain gains when transferred from general tool tasks to high-stakes domain RAG settings?

Comparators: `src_d784c0f0951e`, `src_bf6ff4aab9fe`, `src_139ff817eb0e`, `src_5636f52395f6`, `src_5a2ba9a512a5`.

Validation artifact needed: robustness/uncertainty table with stress tests and error categories.

Failure mode: retrieval improves average accuracy but not uncertainty calibration or safety-critical error profile.

## Distillation takeaways for next phases

1. The strongest downstream risk is not lack of papers; it is weak claim-evidence closure for equations, assumptions, and protocol-level ablations.
2. The next phase (`literature_review`) should prioritize deep extraction for theorem/equation-bearing and benchmark-protocol sections from key comparator papers, not broadening corpus size.
3. `hypothesis_methodology` and `derive_math_methodology` should formalize the trajectory objective and explicitly separate established versus conjectural bridges.
4. `experiment_design` must lock baseline lineage, ablation factors, uncertainty reporting, and CPU-feasible reproducibility details before large runs.
