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
LangChain tutor calls, including streaming.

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

### Pull requests

PRs are squash-merged, so the PR title becomes the commit on `main`, and the changelog line. It must be a [Conventional Commit](https://www.conventionalcommits.org): `<type>(<scope>): <summary>`, with type `feat`, `fix`, `perf`, `docs`, `test`, `refactor`, `chore`, `build`, `ci` or `revert` (scope optional). `.github/workflows/pr-title.yml` fails a PR whose title doesn't match.

### Releasing

Releases are made with [release-please](https://github.com/googleapis/release-please) (`.github/workflows/release-please.yml`, config in `release-please-config.json`). Each image is built once, on `main`, and the image tested on staging is the one that goes to prod.

1. **Release PR.** After each merge to `main`, release-please updates one open PR, `chore(main): release X.Y.Z`. It holds the next version and its `CHANGELOG.md` entry, both worked out from the commit types since the last release: `fix` gives a patch version, `feat` a minor one, and a breaking change (`feat!:`) a minor one too while the version is below 1.0. The PR titles become the changelog, so write them for a reader.
2. **Release.** Merging that PR is the release. release-please tags the merge commit `vX.Y.Z` and publishes the GitHub release, then `release.yml` adds the "Settings by environment" section. The merge commit's `main` build reports `vX.Y.Z` on `GET /`. Once its image is pushed, CI moves the `staging_deploy` tag onto it, and Argo CD deploys it to staging. Dev keeps following `main`. Staging only moves on a release, so merges to `main` during QA don't change it.
3. **QA on staging,** on that build. If something has to be fixed, merge the fix: the release PR then offers the next patch version, and merging it moves staging to that one. Release tags never move.
4. **Prod.** Run **Actions > Deploy to prod > Run workflow** with the tag (`v0.11.0`). `.github/workflows/deploy-prod.yml` checks that the tag's commit is on `main` and that its `main` CI passed (and warns when it isn't the release on staging), adds the `vX.Y.Z_deploy` and `vX.Y.Z` tags to that commit's image without building it again, then creates the `vX.Y.Z_deploy` git tag. Argo CD deploys it. Running it with an older tag rolls prod back to that release.

The API goes before the client: release and deploy the API, then the client. DB migrations are not part of an API release: a release that needs a newer schema says so, and the DB is migrated before it goes to prod.

`pyproject.toml` keeps version `0.1.0`: the version lives in `.release-please-manifest.json`, which only release-please changes. Also leave `appVersion` in `k8s/welearn-api/Chart.yaml` alone: it ends up in the Deployment's selector, which Kubernetes refuses to change, so a bump breaks the Argo CD sync.

### Which version is deployed

`GET /` on each environment returns the running version:

```bash
curl https://api.welearn.k8s.lp-i.dev/ # dev
curl https://api.welearn.k8s.lp-i.xyz/ # staging
curl https://api.welearn.k8s.lp-i.org/ # prod
```

- `semver`: the release (`v0.11.0`) for the image of the commit that merged a release PR; otherwise the commit SHA. The OpenAPI `info.version` is the same value.
- `db_version` and `db_version_expected`: the DB's Alembic revision and the one this API was built against. A difference is only reported, it doesn't block.
- A local `docker build` without build-args, or `make run-poetry`, gives `dev`.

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
- **`src/app/<feature>/`**: One package per feature (`search`, `chat`, `tutor`, `user`, `metric`, `bibliography`, `data_collection`), split into:
  - **`api/`**: the FastAPI router
  - **`domain/`**: Pydantic models and enums
  - **`services/`**: business logic
  - **`infra/`**: database queries and external clients
- **`docker-compose.yml`**: The configuration for Docker Compose.
- **`Dockerfile`**: The Dockerfile for building the application container.
- **`src/app/tests/`**: Unit and integration tests, one folder per feature (`tests/<feature>/`), mirroring `src/app/`.
- **`.env.example`**: Example environment variable file. Copy this to .env and configure it with your settings.
- **`Makefile`**: Contains commonly used commands like make run or make test.

The dependency rules between these packages (`shared` never imports a feature, only `src/app/router.py` imports feature routers, a feature imports only the features below it: `chat` / `tutor` / `metric` / `bibliography` → `search` → `user` → `data_collection`) are enforced by [import-linter](https://import-linter.readthedocs.io/): the contracts live in `pyproject.toml` and run with `lint-imports` as part of `make lint`.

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
