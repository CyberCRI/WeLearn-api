[![CC BY-NC-SA 4.0][cc-by-nc-sa-shield]][cc-by-nc-sa]


![https://welearn-demo.learningplanetinstitute.org](https://welearn-demo.learningplanetinstitute.org/assets/logo-fdaefaa7.png)

## About Us

This repository is maintained by Learning Planet Institute, a non-governmental organization dedicated to The Learning Planet Institute is a global NGO dedicated to transforming education through innovative, collaborative, and inclusive approaches. It fosters the development of sustainable learning ecosystems, promotes lifelong learning, and empowers individuals and communities to actively contribute to solving global challenges. The institute connects diverse stakeholders to create a more equitable and impactful educational future.

## WeLearn API


This project is a web application built with **FastAPI** and **Poetry** for dependency management. It is designed to provide an interface for clients to search for **SDG-classified documents** and leverage **chat capabilities** enhanced by these SDG documents.

The application offers powerful **search** and **chat** endpoints that enable users to:

- **Search for SDG-classified documents**: Clients can search through documents tagged with specific **Sustainable Development Goals (SDGs)** using advanced similarity-based search techniques.
- **Chat functionality**: The chat interface is powered by a **Large Language Model (LLM)**, which is enriched with SDG-specific information to deliver more accurate and context-aware responses.

## Table of Contents

- [Introduction](#introduction)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Requirements](#requirements)
- [Docker Setup](#docker-setup)
- [API Dependency](#api-dependency)
- [Project Structure](#project-structure)
- [License](#license)
- [Contact](#contact)

## Introduction

This project is built with **FastAPI**, **Poetry**, and **Docker Compose**. It creates a **REST API** that allows the client to interact with various services, including:

- **Qdrant Database**: Stores vector embeddings and allows for similarity-based searches, enabling efficient document retrieval.
- **Postgres Database**: A relational database used for storing structured data, such as metadata or user information.
- **LLM Service**: Enhances the client’s experience by generating responses based on the data stored in both Qdrant and Postgres databases.

The application exposes several API endpoints that allow clients to:
- **Search for documents** in the Qdrant database using similarity search.
- **Enhance LLM responses** by utilizing the retrieved documents to provide more relevant, context-aware, and accurate answers.

By combining document search and LLM capabilities, the app ensures intelligent, data-driven interactions, making it easier for users to get the most relevant information.
While it is open-source, **please note that this project is not currently open to external contributions**.

## Features

## API Endpoints

The project exposes several REST API endpoints that allow clients to interact with various features. Below is a list of the main endpoints available in the API:

### Search Endpoints

- **GET** `/api/v1/search/collections`  
  **Description**: Retrieves the corpus or collections of documents available for searching.

- **POST** `/api/v1/search/collections/{collection_query}`  
  **Description**: Performs a search query on a specific collection to retrieve relevant items.  

- **POST** `/api/v1/search/by_slices`  
  **Description**: Allows searching for documents across all slices (segments) by language.

- **POST** `/api/v1/search/by_document`  
  **Description**: Performs a search on all documents, helping to locate content based on specific document data.

### Q&A Operations (OpenAI Integration)

- **POST** `/api/v1/qna/chat/agent`  
  **Description**: Interact in a conversation from the chat interface, using the LLM, and fetching relevant data from WeLearn only if needed.

---

### Example Usage of Search Endpoints

Here’s an example of how you can use the **Search** endpoints:

#### Search Items in a Collection
```bash
curl -X 'POST' \
  'https://API_URL/api/v1/search/collections/COLLECTION_NAME?query=QUERY_TO_SEARCH&nb_results=10' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "sdg_filter": [
    1,
    2,
    3
  ]
}'
```

## Requirements

To run this project locally, you'll need the following tools:

- **Python** (version >= 3.10)
- **Poetry** (version >= 2.1): You can install Poetry by following the instructions [here](https://python-poetry.org/docs/#installation).
- **Docker** (optional, for Docker setup)
- **Docker Compose** (optional, for Docker setup)

### Install Poetry:

To install Poetry, run the following command:

```bash
curl -sSL https://install.python-poetry.org | python3 -
```

Once installed, you can verify Poetry is installed correctly by running:

```bash
poetry --version
```

## Installation

To install and run this project locally, follow these steps:

1. Clone the repository:
```bash
    git clone https://github.com/your-username/project-name.git
```
2. Navigate into the project directory:
```bash
cd WeLearn-api
```
3. Install the dependencies using Poetry:
```bash
poetry install
```
4. Copy and configure the environment variables:
```bash
cp .env.example .env
```
5. Update the .env file with the appropriate values for your local setup.
6. (Optional) If you prefer to run the app with Docker Compose, see Docker Setup.

## Usage

Once you have the app set up locally, you can use the application by navigating to the appropriate URL in your browser.

Run the FastAPI app
To run the FastAPI app locally (without Docker), use the following command:

```bash
poetry run uvicorn app.main:app --reload
```

The app will be available at http://localhost:8000/.

### LLM environmental estimates

When LangSmith tracing is enabled (`LANGSMITH_TRACING_ENABLED=true`), completed
LangChain Mistral model calls include an `ecologits` object in their LangSmith
metadata. It contains estimated energy, greenhouse gas emissions and other
impacts, including any EcoLogits warnings or errors. This covers chat and
LangChain tutor calls, including streaming; BAML calls are not covered.

To inspect an estimate in LangSmith, select the individual Mistral model run
(the child of a tutor operation or chat agent) and open its metadata. In the
full run JSON, estimates live at `extra.metadata.ecologits`, not in the
`outputs.generations` or `llm_output` token-usage fields. Restart the API after
updating the instrumentation; existing traces are not backfilled.

EcoLogits estimates are not measurements. They use the model, token usage,
request latency and provider's default data-center assumptions. A missing token
usage or unsupported model is reported in the run metadata and logs, not as a
zero estimate. EcoLogits currently does not model input-token impacts; failed
calls, cache hits and incomplete streams may not have an estimate. See the
[EcoLogits methodology](https://ecologits.ai/latest/methodology/).

The shared `ImpactAttribution` contract defines model-run metadata for future
per-user estimates: `principal_kind` is `account`, `guest` or `unattributed`.
Account and guest runs carry a `welearn_user_id` UUID string; unattributed runs
omit it. It is separate from chat's existing `owner_user_id`.
`user.services.impact_attribution.resolve_impact_attribution` reads existing
identity without creating or linking users or sessions. A verified bearer token
resolves an existing account; without one, only active anonymous sessions resolve.
A conflicting or unreadable session, invalid authorization, or identity lookup
failure leaves the request unattributed, with a diagnostic. This telemetry helper
does not authorize requests or enforce access limits: existing guards still do.
It verifies tokens directly because the account-access helper can write a
first-login access date to Keycloak.

Both chat endpoints (`/qna/chat/agent` and `/qna/chat/agent_stream`) resolve this
identity before model execution and propagate it to individual model-run metadata
alongside `ecologits`, independently of thread ownership. Streaming carries the
resolved identity through the response generator.

LangChain tutor routes (`/tutor/files/content`, `/tutor/syllabus`,
`/tutor/syllabus/feedback`, and `/tutor/course/*`) also resolve identity once per
request and pass it explicitly to each model call. Attribution stays the same
across structured-output retries, multi-part course reading, adaptation proposals
and their verification calls, and all legacy syllabus agents. Prompt, language
and operation metadata are preserved. Identity is not stored on the shared model.
BAML routes remain excluded, and historical traces are not backfilled.

#### Verifying attribution on completed traces

Run the mocked-provider trace checks locally (no model or LangSmith requests):

```bash
poetry run pytest src/app/tests/shared/test_llm_impact.py src/app/tests/tutor/test_tutor_api.py -q --no-cov
```

These tests inspect the serialized LangSmith model-run completion updates, not
only parent traces or invocation configs. They cover both chat response modes,
every covered tutor route (including legacy syllabus agents), account/guest/
unattributed identities, structured-output retries, multi-part reading,
adaptation re-proposals and verification, and concurrent requests. Tutor response
payloads are compared with tracing enabled and disabled; disabled tracing must
not calculate EcoLogits estimates.

A live LangSmith inspection remains a separate deployment acceptance check; the
test suite does not upload traces. In an explicitly approved non-production
project, using synthetic users and course/chat content:

1. Exercise both chat modes and each covered tutor route, including a retry or
   multi-call flow. Include account, guest and invalid/conflicting identity cases.
2. Inspect **each completed model child run**: `extra.metadata` must contain the
   expected `principal_kind`, the correct UUID string only when attributed, and
   `ecologits` (or its explicit estimation error). Existing prompt, language and
   operation metadata must remain present where applicable.
3. Run two users concurrently and confirm each model child retains its own user
   ID. Do not aggregate parent operations as additional model calls.
4. Confirm normal responses, thread access and guest quota behavior, then disable
   tracing and confirm requests still succeed without environmental estimation.

Run Common Development Tasks with Makefile
We’ve included a Makefile for common tasks to streamline the setup and development process. For example:

Run Tests:

```bash
make test
```

Run App:

```bash
make run-poetry
```

### Code style

Everyone uses the same formatter and linter rules, enforced in CI:

- **black** (formatting) and **isort** (import order): `pyproject.toml` `[tool.black]` and `.isort.cfg`, 88 columns, Python 3.12 target.
- **flake8** (lint): `.flake8`.
- **import-linter** (architecture rules): `pyproject.toml` `[tool.importlinter]`.
- **Editors**: `.editorconfig` covers whitespace and indentation in every editor. VS Code users get format-on-save with the project's black and isort from `.vscode/settings.json`; install the extensions it recommends.

```bash
make lint                # format the code (rewrites files) and run the linters
make lint-check-poetry   # check without rewriting, as CI does
```

Install the git hooks once per clone:

```bash
make install-hooks   # points git at .githooks/
```

- `pre-commit` runs the [pre-commit](https://pre-commit.com) hooks in `.pre-commit-config.yaml` on the staged files: black and isort (they fix files, re-stage and commit again), flake8, import-linter, and generic checks (whitespace, YAML/TOML/JSON validity, merge markers, large files, private keys). Run them on the whole repo with `poetry run pre-commit run --all-files`.
- `pre-push` runs the full CI checks (`make ci-poetry`).

Skip a hook once with `--no-verify`.

For more details on available tasks, check the Makefile or run make to see the list of available commands.

### API Dependency
This project relies on an external REST API for certain features. Some functionality of the application may not work properly if the API is down or unreachable.

You can check the status and setup instructions for the API in the API repository.

### Docker Setup
If you prefer to run the application using Docker, follow these steps:

Ensure Docker and Docker Compose are installed on your system.

Run the following command to start the application and its dependencies:

```bash
docker-compose up
```

The app should now be available at http://localhost:8000/.

To stop the app, use:

```bash
docker-compose down
```

## Project Structure
Here’s an overview of the project directory structure:

- **`src/main.py`**: The entry point of the FastAPI app.
- **`src/app/`**: Contains the FastAPI application code, organised by feature.
- **`src/app/router.py`**: Combines the routers of every feature under `/api/v1`.
- **`src/app/core/`**: Configuration and app lifespan.
- **`src/app/shared/`**: Code used by several features (domain models, database session, logging, security, middleware). It never imports from a feature.
- **`src/app/<feature>/`**: One package per feature (`search`, `chat`, `tutor`, `user`, `metric`, `micro_learning`, `bibliography`, `data_collection`), split into:
  - **`api/`**: the FastAPI router
  - **`domain/`**: Pydantic models and enums
  - **`services/`**: business logic
  - **`infra/`**: database queries and external clients
- **`src/app/baml_src/`**, **`src/app/baml_client/`**: BAML sources and the generated client (`make generate-baml`).
- **`docker-compose.yml`**: The configuration for Docker Compose.
- **`Dockerfile`**: The Dockerfile for building the application container.
- **`src/app/tests/`**: Unit and integration tests, one folder per feature (`tests/<feature>/`), mirroring `src/app/`.
- **`.env.example`**: Example environment variable file. Copy this to .env and configure it with your settings.
- **`Makefile`**: Contains commonly used commands like make run or make test.

The dependency rules between these packages (`shared` never imports a feature, only `src/app/router.py` imports feature routers) are enforced by [import-linter](https://import-linter.readthedocs.io/): the contracts live in `pyproject.toml` and run with `lint-imports` as part of `make lint`.

## License

This work is licensed under a
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License][cc-by-nc-sa].

[![CC BY-NC-SA 4.0][cc-by-nc-sa-image]][cc-by-nc-sa]

[cc-by-nc-sa]: http://creativecommons.org/licenses/by-nc-sa/4.0/
[cc-by-nc-sa-image]: https://licensebuttons.net/l/by-nc-sa/4.0/88x31.png
[cc-by-nc-sa-shield]: https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg

## Contact
If you have any questions or need further information, feel free to reach out at:

Email: welearn@learningplanetinstitute.org
