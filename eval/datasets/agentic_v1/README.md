# Agentic RAG evaluation v1

This suite contains separate development and frozen evaluation corpora, with
disjoint authored question families. References were defined and checksummed
before running the new workflow. Report scores describe deterministic stub RAG
on this fixture.

The evaluation includes independent clauses requiring two or three documents,
ordinary one-step queries, an identifier and a paraphrase cue, missing
sub-questions, ambiguity, contradictory evidence, an unsafe evidence passage,
and two levels of out-of-scope or insufficient evidence. One controlled case
hides the same gold passage from every strategy at the initial retrieval depth.

Answer-key agreement requires all authored fact groups. Relevance is the
share of published answers that match at least one authored requested fact.
Multi-document completeness additionally requires citations from the specified
number of relevant sources. Citation recall uses all passage labels, including
the evidence for expected refusals. Correct abstention counts genuine refusals.
Exact refusal-reason accuracy additionally requires the authored reason.
Routing accuracy compares classifier categories against authored surface-level
labels. Evidence-based ambiguity and contradiction are scored through refusal
rather than requiring the router to predict what the corpus will contain.
