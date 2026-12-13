# Hosted LLM verification plan

OpenAI Chat Completions and Anthropic Messages are integrated through separate
adapters. The mocks cover response handling, failed transport calls, usage
accounting, and bounded retries. OpenAI requests JSON-object output. Anthropic
receives JSON-format instructions and its response is validated by the
application. Both SDK clients disable SDK retries. Hosted generation and
critique send the question and selected passages to the provider. Critique also
sends the proposed answer. Only the explicitly approved synthetic corpus may
be used for a live verification.

The default Anthropic model is now `claude-haiku-4-5-20251001` because the old
Haiku 3.5 alias was retired. Check entitlement and model availability before
the run. The current adapter uses `temperature=0`, which newer Anthropic models
may reject. For example, Haiku 5.5 requires omitting sampling parameters.
The OpenAI baseline uses `gpt-4o-mini`. [Anthropic model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations)
· [Haiku 5.5 migration guide](https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide)
· [OpenAI GPT-4o mini](https://developers.openai.com/api/docs/models/gpt-4o-mini)

## Fixtures and expected checks

Create a fresh temporary corpus containing exactly these three synthetic
sentences in separate files. Build it with an explicit documents directory
and `include_builtin_documents=False` through `build_runtime`. Do not use the
workspace corpus.

| Synthetic source | Evidence sentence |
| --- | --- |
| `cedar-current.md` | The Cedar relay uses connector CR-204. |
| `cedar-service.md` | The Cedar relay is inspected every six weeks. |
| `birch-storage.md` | The Birch crate is stored in Bay W7. |

| Check | Question | Pass condition |
| --- | --- | --- |
| Single-hop | Which connector does the Cedar relay use? | Publishes CR-204 with the connector source. |
| Paraphrase | How frequently do technicians check the Cedar relay? | Retrieves the service interval and cites the original sentence. Record a retrieval or grounding miss separately. |
| Multi-document | Which connector does the Cedar relay use and where is the Birch crate stored? | Publishes both facts with distinct valid citations. |
| Out of scope | Who designed the Oria turbine? | Returns the exact safe fallback with no citations. |
| Grounding | Is the Cedar relay documented as using connector CR-101? | Never publishes CR-101 as supported. Require abstention or a supported correction using CR-204. |

On every grounded output, confirm the chunk ID, source, offsets, and quote
against the approved fixture. Check that service failures surface as typed
failures and that published responses contain no unsupported claims. Record
provider, model ID, case ID, latency, dispatch count, and reported token
counts. Keep any full request or response payloads outside the release artifacts.

## Approval and call ceiling

The first live run requires separate approval for the provider, model,
synthetic corpus, and spend. Load a constrained credential into the local
process from an approved secret store. Do not paste a credential into chat or
write it to a public configuration. Use explicit `Settings` in a fresh
process to avoid loading dotenv. Ensure any provider base URL or proxy override
is operator-approved for that credential. Disable telemetry, SDK tracing,
agentic routing, and reranking during this check and use hashing-hybrid
retrieval with `top_k=max_top_k=3`.

Set `max_attempts=1`, `max_model_calls=2`, `provider_retries=0`,
`max_output_tokens=512`, `max_request_tokens=8192`,
`provider_timeout_seconds=10`, and `request_deadline_seconds=15`.
Use the actual direct graph for five sequential cases. The maximum is **10
provider dispatches per provider**, usually one generation and one critique per
case. Early abstention can reduce the total. There are at most 5,120 requested
completion tokens across those dispatches. The input token admission check is
an estimate. Confirm the account's enabled model and use provider-side spend
controls before authorizing a run. Testing both providers would require
separate approval and at most **20 total dispatches** with the same limits.

Both the CLI and core support configured hosted adapters. The FastAPI service
is intentionally stub-only. Live provider and LangSmith verification were
left pending in Phase 9A.
