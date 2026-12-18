# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Rules for agents (mandatory)

- **Never install, add, upgrade or remove packages without explicit human approval.** This covers `poetry add/remove/update/install`, `pip install`, edits to the dependencies in `pyproject.toml` or `poetry.lock`, and system packages. If a task seems to need a new dependency, stop and ask, explaining why it is needed.
- **Never commit to or push to `main`.** Work on a feature branch. Commit and push only when a human asks, and never force-push. Changes reach `main` only through a pull request reviewed by a human.
- These rules are enforced in `.claude/settings.json`. Package commands and edits to `pyproject.toml` or `poetry.lock` ask for approval. The hook `.claude/hooks/protect-main.sh` blocks commits on `main`, pushes to `main`, and force-pushes.

## Commands

The project uses Poetry. The virtualenv lives in `.venv/`, and Python is 3.12–3.14; the Docker image uses 3.14.

```bash
poetry install                     # install deps (incl. dev group) — human approval required, see rules above
make run-poetry                    # uvicorn src.main:app --reload (port 8000)
make test-poetry                   # full pytest run with coverage gate (--cov-fail-under=90)
make lint                          # flake8, isort, black, lint-imports
make openapi-poetry                # regenerate openapi.json (the API/client contract) — commit it with the code change
make docs-settings                 # regenerate docs/settings.md (flags and limits by environment) — commit it with the change
```

- **Single test:** `poetry run pytest src/app/tests/search/test_search_api.py::SearchTests::test_search_items_no_query -q`. Add `-k pattern` to select by name.
- **Test env vars:** `pytest.ini` injects every required env var through `pytest-env`, so no `.env` is needed to run tests.
- **Lint fixes files:** `make lint` runs `isort src` and `black src` without `--check`, so it **rewrites files**. Run it before committing, then review the diff.
- **Dependency contracts:** `lint-imports` enforces the import rules in `pyproject.toml` (`[tool.importlinter]`) and fails the build on a violation.
- **CI and releases:** `.github/workflows/ci.yml` runs lint and tests on every push and builds the image, but only pushes it and creates the `<ref>_deploy` tag for `main`, manual runs and branches whose open PR has the `preview` label. Tags start no CI run. Releases come from release-please (`.github/workflows/release-please.yml`): merging its release PR tags `vX.Y.Z`, the `main` build of that commit reads the version from `.release-please-manifest.json` (reported on `GET /`) and moves the `staging_deploy` tag (followed by staging) onto it, and `.github/workflows/deploy-prod.yml` (run by hand) sends that same image to prod by creating `vX.Y.Z_deploy`. Never edit the manifest or `CHANGELOG.md` by hand, and never bump `appVersion` in `k8s/welearn-api/Chart.yaml` (it is in the Deployment selector, so the Argo CD sync fails). `.github/workflows/pr-title.yml` fails a PR whose title is not a Conventional Commit: PRs are squash-merged, and the titles become the changelog. See "Releasing" in the README.

## Architecture

FastAPI service for the WeLearn platform: semantic search over a Qdrant vector store, RAG chat, and an LLM "tutor" that generates course syllabi. Postgres holds documents, users and sessions, analytics, and LangGraph checkpoints. Its ORM models come from the external `welearn-database` package (`welearn_database.data.models`); they are not defined in this repo.

### Request path

- **Entry point:** `src/main.py` builds the app and registers the middleware (`MonitorRequestsMiddleware`, process-time header, CORS) and the exception handlers.
- **API key:** `src/app/router.py` mounts every feature router under `settings.API_V1_STR` (`/api/v1`) with `Depends(get_user)`. Every API route therefore requires an `X-API-Key` header, which `shared/infra/security.py` checks against hashed keys in the DB. `/health` and `/` sit outside this router.
- **Startup (`src/app/core/lifespan.py`):**
  - creates the shared Qdrant client, `app.state.qdrant` (`AsyncQdrantClient`);
  - opens the chat agent memory's Postgres connection pool (`chat/infra/agent_memory.py`);
  - initialises the shared `ChatMistralAI` model (`tutor/services/tutor.py::chat_model`), also used by the file summary extractor (`tutor/services/extractor.py`);
  - configures LangSmith tracing;
  - preloads the embedding models listed in `EMBEDDING_MODELS_TO_PRELOAD` (`search/services/search.py::preload_embedding_models`). The API answers no request until they are loaded. A model that fails is logged and skipped. `pytest.ini` sets the list to `[]`.
- **API contract (`openapi.json`):**
  - The OpenAPI schema FastAPI generates is the single source of truth between this API and WeLearn-client. It is committed at the repo root, and the client generates its TypeScript types from it (`yarn gen:api` in WeLearn-client).
  - After changing a route, a Pydantic model it uses, or a `response_model`, run `make openapi-poetry` and commit `openapi.json`. `src/app/tests/shared/test_openapi_contract.py` fails when the committed file is stale.
  - The `openapi-contract` workflow runs `oasdiff breaking` on PRs that touch `openapi.json`. Breaking a field the client uses means changing the client in step: prefer additive changes.
  - Every route declares what it returns: a `response_model` (or a return annotation) with a dedicated Pydantic model, never a bare `dict` or an ORM object. Input and output models are separate. Responses that are not JSON (SSE, RIS text) declare their content type in `responses=`.
  - Operation ids are `<tag>-<function name>` (`shared/api/openapi.py::generate_operation_id`). An explicit `operation_id=` overrides it; keep the MCP ones.
  - JSON fields stay snake_case: the client and MCP consumers depend on it.
  - Errors are documented by `shared/domain/responses.py::ErrorResponse` (`{"detail": ...}`); raise domain errors with `detail={"message", "code"}` (see `shared/domain/exceptions.py`), the client reads `detail.code`.
- **MCP:** when `MCP_ENABLED`, `fastapi-mcp` exposes selected operations at `/mcp`. Operations are chosen by `operation_id`: `get_corpus_list` and `search_by_document`. Renaming those operation ids breaks the MCP interface.

### Feature-sliced layout (enforced)

`src/app/<feature>/` holds `api/` (router), `domain/` (Pydantic models), `services/` (logic) and `infra/` (DB queries and external clients).

The features are `search`, `chat`, `tutor`, `user`, `metric`, `bibliography` and `data_collection`.

`data_collection` has no router; other features call it to record analytics.

import-linter enforces four rules:

- `src.app.shared` must **not** import any feature.
- Only `src/app/router.py` may import a feature's `api` package.
- Feature routers are independent of each other.
- A feature imports only the features below it: `chat`, `tutor`, `metric`, `bibliography` (independent of each other) → `search` → `user` → `data_collection` → `shared`. It's the same order as in WeLearn-client. When a lower feature needs something from a higher one, the caller passes it in (e.g. the tutor router builds the text `register_syllabus_data` stores), or the code moves down to `shared/` (e.g. `shared/infra/sessions.py`, `shared/infra/consents.py`).

Code that several features need goes in `shared/`. That includes domain exceptions, `documents.py` models, `infra/db.py` (`session_maker`), and logger/decorator utils.

### Key cross-cutting pieces

- **Search:** `search/services/search.py::SearchService` embeds the query locally with HuggingFace models loaded from `../models/embedding/<model>/`, relative to the CWD. The models are cached per process in `SearchService.model`; one that was not preloaded loads on the first search that needs it. It then queries Qdrant and joins the hits with Postgres document data. Collections follow the pattern `collection_welearn_<lang>_<model>`.
- **Chat:**
  - **Stack:** `chat/services/abst_chat.py::AbstractChat` wraps LangChain `create_agent` with `ChatMistralAI`. The agent's search tool is in `chat/services/agent.py`.
  - **Agent memory:** conversations persist through LangGraph `AsyncPostgresSaver` in the `agent_related` schema, keyed by `thread_id`. `chat/infra/agent_memory.py` holds one connection pool per process (at most `CHAT_DB_POOL_MAX_SIZE` connections); `agent_memory()` gives each request its own checkpointer on it. The agent graph is built once per process (`get_chat_service` returns one service) and bound to each request's checkpointer.
  - **Streaming:** endpoints return SSE through generators in `chat/services/chat_utils.py`.
- **Tutor:** there are two generation paths.
  - **LangChain path (`tutor/services/tutor.py` + `syllabus.py`):**
    - used by `/tutor/syllabus`;
    - single pass when `TUTOR_SINGLE_PASS=True` (the default);
    - otherwise falls back to the legacy three-agent chain in `agents.py`.
  - **Syllabus v2 (`tutor/services/llm.py`, LangChain + LangSmith):**
    - every LLM function goes through `structured_call(prompt_name, lang, schema, data, variables)`: Pydantic output, one retry, then `UnusableLLMOutputError` (502);
    - prompts are files, one per function, written in English: `tutor/domain/prompts/<name>.md` (Jinja2, trusted `variables` only). `lang` only sets the answer's language (rule added by the code, `{{ output_language }}` in the template); there are no per-language copies. **To change a prompt, edit that file** and read `prompts/README.md`;
    - untrusted text (the course, WeLearn resources) only goes in `data`, sent as tagged blocks in the human message; never interpolate it into a prompt file;
    - each LLM call has `TUTOR_LLM_TIMEOUT_SECONDS`; a timeout or a provider error raises `LLMUnavailableError` (503 `LLM_UNAVAILABLE`), not retried. A step that can do without one answer catches `llm.LLM_FAILURES`;
    - the `/tutor/course/*` routes depend on `course_limits.course_llm_request`: per session, 2 LLM requests in flight and a request window (429), in the memory of the pod. The routes that take the course back call `ensure_course_fits` (413 `COURSE_TOO_LARGE`); a guest's adaptation counts against the `adaptation` daily quota;
    - `make eval-tutor` runs the prompts on `src/app/tests/tutor/llm/cases/` with the real model (unittest, skipped unless `TUTOR_EVAL=1`, so never in `make test-poetry` or CI). Register a prompt and its schema in `harness.py::EVALUATED_PROMPTS`.
- **Sessions and users:**
  - Anonymous sessions use the `x-session-id` cookie or header.
  - Optional Keycloak bearer tokens are verified in `user/infra/keycloak.py`.
  - `user/services/session.py` resolves a request to `(user_id, session_id)`.
  - `user/services/auth_events.py` records sign-ups, new accounts, logins (once per Keycloak session, the token's `sid`) and logouts in `user_related.auth_event`, read by Grafana. No email or name is stored, and a failure to record is logged and never breaks authentication.
  - `data_collection` only records while a campaign is active, for two kinds of users: every user whose `Origin` matches `DATA_COLLECTION_ORIGIN_PREFIX` (workshops), and the participants of a study, who joined it through its invitation link (`research_cohort`) and whose latest research choice for it is a yes. The "any campaign active" state is cached for 6 hours per pod.
- **DB access:**
  - Queries are synchronous SQLAlchemy calls (`with session_maker() as s:`) in `*/infra/queries.py`.
  - Async routes must call them through `run_in_threadpool`; a few places don't yet, which is a known issue.
- **Settings:**
  - Values come from `src/app/core/config.py::Settings` (pydantic-settings, reads `.env`).
  - Use `get_settings()` from `shared/utils/dependencies.py` rather than instantiating `Settings`.
  - `docs/settings.md` lists every `bool`, `int` and `float` setting with a default, as each environment gets it: `k8s/welearn-api/values.<env>.yaml`, else `values.yaml`, else the default. The comment above a field in `config.py` is its description; its first sentence goes in the table. After changing a setting, its default or a Helm value, run `make docs-settings` and commit the page: `src/app/tests/core/test_settings_doc.py` fails while it is out of date. When a release is published, `.github/workflows/release.yml` adds the same tables to its GitHub release notes.

### Gotchas

- **Let domain errors propagate.** The exceptions in `shared/domain/exceptions.py` subclass `WeLearnError(Exception)`, and the handler in `shared/api/errors.py` maps them to their status and `{"detail": {"message", "code"}}`. Raise them from services or queries and don't re-map them in routers. A generic `except Exception` catches them too, so put `except WeLearnError: raise` and `except HTTPException: raise` before one, and never return `str(e)` in a 500.
- **Mock the API key in route tests.** Most tests are `unittest.TestCase` classes using `TestClient(app)`. API tests must patch `src.app.shared.infra.security.check_api_key_sync` (e.g. `MagicMock(return_value=True)`) and send `X-API-Key`.
- **Patch where a name is used.** Patch DB queries at the module that imports them, e.g. `src.app.user.api.router.get_user_bookmarks_sync`, not where they are defined.
- **Tutor files missing from coverage.** `.coveragerc` omits `tutor/services/tutor.py` and `tutor/services/agents.py`.

## Conventions

- **Logging:** use the project logger, `from src.app.shared.utils.logger import logger as utils_logger; logger = utils_logger(__name__)`, with `%s`-style arguments rather than f-strings.
- **Tests:** they live in `src/app/tests/<feature>/`, mirroring the source tree.
- **Commit messages:** follow conventional prefixes (`feat(scope):`, `chore:`, `refactor(...)`, `security:`).
