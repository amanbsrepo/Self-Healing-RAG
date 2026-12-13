# Observability evaluation v1

The development and evaluation splits use separate synthetic corpora and disjoint
question families. Questions in the same family stay in one split. The checksums
in `freeze.json` were recorded before executing the suite. Some cases run the
ordinary stub. Others inject an authored draft into the real stub critic, or use
the existing controlled fault fixture to exercise graph recovery and failure paths.
Each report identifies which path the case used. The reference answers, categories,
and refusal reasons are authored labels.

## Human review rubric

Use the question, supplied evidence, rendered answer and citations together.
Reviewers score each dimension independently on a 0–2 scale. Mark a dimension
inapplicable when an expected refusal publishes no factual answer. Record observed
counterexamples and which evidence supports each decision.

| Dimension | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Correctness | Central fact is wrong or contradicted | Minor factual error or qualified uncertainty | All material facts agree with the reference and evidence |
| Completeness | Core requested information absent | Some required facts or sources omitted | All required subquestions and sources covered |
| Faithfulness | Material claim is unsupported | Support is weak or some claims lack evidence | Every material claim follows from the supplied evidence |
| Relevance | Answer addresses a different question | Addresses the question with distracting material or omissions | Directly answers the question or explains the appropriate refusal |
| Citation quality | Missing or misleading citations | Some claims have adequate evidence links | All material claims have accurate, sufficiently specific citations |

Record a service error as an operational failure. For ambiguity or conflicting
sources, inspect whether the reason accurately describes the situation and whether
the answer avoids committing to unsupported facts. Consider exact and paraphrased
wording on the same merits. Use a second reviewer to adjudicate disagreements if
this rubric is applied in a future study. Phase 5 did not perform human review.
