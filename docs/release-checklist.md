# Release preparation

This workspace came from a ZIP and has no Git metadata. Phase 9A prepared the
files and verified local behavior. The original repository remains the target
for a later, separately authorized update.

## Transfer boundary

| Include after review | Keep local |
| --- | --- |
| `self_healing_rag/`, `tests/`, entry points, packaging files, dependency locks, and scripts | `.venv/`, caches, bytecode, temporary files, and local environment files |
| `README.md`, `docs/`, and configuration examples with empty credential fields | Credentials, real documents and PDFs, and local uploads |
| `eval/datasets/`, `eval/questions*.json`, `eval/run_eval.py`, `make_questions_100.py`, and the historical synthetic reports under `eval/baseline/` and `eval/results*/` | Generated `eval/.runtime/` reports and traces, private FAISS snapshots, and model caches |
| Docker and workflow files, the two `.gitkeep` markers below `data/`, and vendored Swagger assets with license, notices, and their manifest | The ZIP workspace itself, local Docker volumes, and logs |

Only directory markers from `data/` belong in this release. Ship synthetic
benchmark fixtures from `eval/datasets/`. Keep original personal documents
in their local location. The Git and Docker ignore rules are separate
boundaries. The Docker context uses an allowlist for source and required assets.

The source workspace has no top-level project license. Confirm the license
and permissions on the original repository before publishing. The vendored
Swagger UI license and notice apply to those assets. [GitHub guidance on repository licenses](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)

## Update the original repository after authorization

1. Confirm ownership and the target repository URL,
   [amanbsrepo/Self-Healing-RAG](https://github.com/amanbsrepo/Self-Healing-RAG).
   Clone that repository into a separate clean directory so it retains the
   existing commits and branches. Create a local review branch from the
   repository's default branch.
2. Review the clone's tracked file list before transferring anything. An
   ignore rule does not untrack an existing file. If an existing tracked path
   contains personal material or credentials, pause for an explicit decision
   about remediation. The ZIP audit says nothing about earlier remote commits.
3. Transfer the reviewed files in the table. Leave all excluded paths in the
   existing local workspace. Review the full changed-path list and stage
   explicitly reviewed paths.
4. Run a redacted secret scan against the staged changes and review the
   complete diff locally. Use these commands in the authorized Phase 9B clone.

   ```bash
   git status --short --untracked-files=all
   git diff --stat
   git diff --cached --name-status
   gitleaks git --staged --redact=100 .
   git diff --cached --check
   git diff --cached
   ```

   Use a locally installed Gitleaks version that supports the `git --staged`
   command. Keep scanner reports and full diffs with sensitive findings
   local. [Gitleaks usage](https://github.com/gitleaks/gitleaks)
5. Run the lightweight, cached-model, native FAISS, API, and container checks.
   Review the local demo and have the release owner approve the exact staged
   changes. Publish through the repository's ordinary branch and pull-request
   workflow only after authorization. Verify the GitHub Actions result before
   claiming remote CI passed.
