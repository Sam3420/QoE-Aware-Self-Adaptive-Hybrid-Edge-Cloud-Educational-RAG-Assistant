# QoE-Aware Self-Adaptive Hybrid Edge-Cloud Educational RAG Assistant

An educational AI assistant designed to provide personalized, knowledge-grounded, and eventually self-adaptive learning assistance across edge and cloud environments.

The system is developed incrementally through multiple phases, beginning with the core educational assistant and progressively introducing personalization, educational resource recommendation, RAG, voice interaction, QoE evaluation, experience memory, adaptive intelligence, and hybrid edge-cloud execution.

---

## Current Implementation Status

**Implemented:** Phases 1–8  
**Next planned phase:** Phase 9 - Monitoring + QoE Evaluation

| Phase | Component | Status |
|---|---|---|
| Phase 1 | Foundation and Data Layer | ✅ Implemented |
| Phase 2 | Basic Text-Based Educational Assistant | ✅ Implemented |
| Phase 3 | Learner Personalization | ✅ Implemented |
| Phase 4 | YouTube Educational Resource Recommendation | ✅ Implemented |
| Phase 5 | Knowledge Preparation + RAG + FAISS | ✅ Implemented |
| Phase 6 | CRAG / Retrieval Improvement | ✅ Implemented |
| Phase 7 | Speech-to-Text (STT) | ✅ Implemented |
| Phase 8 | Text-to-Speech (TTS) | ✅ Implemented |
| Phase 9 | Monitoring + QoE Evaluation | 🔲 Planned |
| Phase 10 | Experience Memory | 🔲 Planned |
| Phase 11 | Adaptive Intelligence | 🔲 Planned |
| Phase 12 | Hybrid Local-Cloud Routing | 🔲 Planned |
| Phase 13 | Local Model Hosting | 🔲 Planned |

---

# System Overview

The project aims to evolve from a basic educational assistant into a **QoE-aware, self-adaptive hybrid edge-cloud educational AI system**.

The overall planned architecture is:

```text
                         ┌─────────────────┐
                         │     LEARNER     │
                         └────────┬────────┘
                                  │
                           Text / Speech
                                  │
                                  ▼
                         ┌─────────────────┐
                         │ Personalization│
                         └────────┬────────┘
                                  │
                                  ▼
                    ┌──────────────────────────┐
                    │ YouTube Recommendation   │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                    ┌──────────────────────────┐
                    │ Knowledge Preparation    │
                    │ Transcript → Chunks      │
                    │ → Embeddings → FAISS     │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                    ┌──────────────────────────┐
                    │       RAG / CRAG         │
                    │ Retrieval + Evaluation   │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                    ┌──────────────────────────┐
                    │      AI Generation       │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                           AI Response
                                 │
                                 ▼
                                TTS
                                 │
                                 ▼
                             LEARNER

             ──────────── CLOSED LOOP ────────────

                    Monitoring + QoE Evaluation
                                 │
                                 ▼
                       Experience Memory
                                 │
                                 ▼
                       Adaptive Intelligence
                                 │
                                 ▼
                         Runtime Policy
                                 │
                                 ▼
                     Hybrid Edge-Cloud Routing
                         ┌───────┴───────┐
                         ▼               ▼
                    Local Model     Cloud Model
                         │               │
                         └───────┬───────┘
                                 │
                                 ▼
                           AI Response
```

---

# Implemented Architecture

## Phase 1 - Foundation

The foundation establishes the core data and storage layer required by the educational assistant.

Implemented functionality includes:

- Database and storage foundation
- Learner profiles
- Learning sessions
- Interaction records
- Runtime configurations
- Edge-first configurable storage
- Learner/session ownership relationships

The Phase 1 data model provides the foundation used by subsequent phases.

---

## Phase 2 - Basic Text-Based Educational Assistant

Phase 2 introduced the first working AI interaction pipeline.

```text
LearnerProfile
      ↓
LearningSession
      ↓
Text Question
      ↓
Assistant Service
      ↓
LLM Provider
      ↓
Groq API
      ↓
openai/gpt-oss-120b
      ↓
Generated Response
      ↓
Interaction Persistence
      ↓
Response to Learner
```

Implemented functionality:

- Text-based question API
- Assistant interaction service
- Minimal LLM provider interface
- Groq API integration
- `openai/gpt-oss-120b` on Groq
- Interaction persistence
- Question and response storage
- Latency recording
- Model metadata recording
- Provider error handling
- Environment-based API configuration

Hugging Face-specific functionality is isolated behind the LLM provider/service abstraction so that the implementation can later be replaced by another inference provider.

---

## Phase 3 - Learner Personalization

Phase 3 introduces structured educational personalization.

Implemented functionality includes:

- Preferred language
- Learner competency/proficiency information
- Educational interests/topics
- Learning preferences
- Pre-assessment or competency information
- Personalization context generation
- Structured typed personalization context
- Integration of personalization context with the Assistant Service

The intended flow is:

```text
Learner
   ↓
Learner Profile
   ↓
Educational Preferences
   ↓
Competency Information
   ↓
Personalization Context
   ↓
Assistant
```

Personalization is intentionally limited to educational context and does not implement adaptive policy selection.

---

## Phase 4 - Personalized YouTube Educational Recommendations

Phase 4 introduces educational resource discovery.

```text
Learner Topic / Query
        +
Personalization Context
        ↓
Resource Recommendation Service
        ↓
YouTube Data API
        ↓
Candidate Educational Videos
        ↓
Filtering / Ranking
        ↓
Personalized Recommendations
        ↓
Resource Selection
        ↓
Persistence
```

Implemented functionality includes:

- Topic-based educational resource search
- YouTube Data API integration
- Language-aware recommendations
- Personalization-aware filtering/ranking
- Educational resource metadata handling
- Resource selection
- Learning-session/resource association
- Provider isolation
- Environment-based YouTube API configuration

The system does not scrape YouTube pages.

---

## Phase 5 - Knowledge Preparation + RAG

Phase 5 introduces knowledge preparation and retrieval-augmented generation.

```text
Educational Video
       ↓
Transcript
       ↓
Preprocessing
       ↓
Content Chunks
       ↓
Embeddings
       ↓
FAISS Vector Index
       ↓
Relevant Chunks
       ↓
Retrieved Context
       ↓
LLM
       ↓
Grounded Response
```

Implemented functionality includes:

- Transcript acquisition
- Transcript preprocessing
- Educational content chunking
- Embedding generation
- Embedding storage
- FAISS vector search
- Relevant-context retrieval
- Retrieval-augmented generation
- Passing retrieved context to the LLM

The RAG pipeline is designed around educational content obtained from selected learning resources.

---

## Phase 6 - CRAG / Retrieval Improvement

Phase 6 improves the reliability of the retrieval pipeline.

```text
User Question
     ↓
Initial Retrieval
     ↓
Retrieved Context
     ↓
Retrieval Evaluation
     ↓
Sufficient?
   /      \
 Yes       No
  ↓        ↓
LLM    Refine / Correct Retrieval
            ↓
       Improved Context
            ↓
            LLM
```

Implemented functionality focuses on evaluating retrieved information and improving retrieval when the initial context is insufficient.

The goal is to improve grounding and retrieval quality without introducing the adaptive intelligence planned for later phases.

---

## Phase 7 - Speech-to-Text

Phase 7 introduces speech input.

```text
Student Speech
      ↓
Speech-to-Text
      ↓
Text Question
      ↓
Existing Assistant Pipeline
```

The STT model used is:

```text
ai4bharat/indic-conformer-600m-multilingual
```

Inference is performed through the Hugging Face inference layer rather than local model hosting.

This allows the speech interface to feed into the existing text-based educational assistant without redesigning the core interaction workflow.

---

## Phase 8 - Text-to-Speech

Phase 8 introduces spoken AI responses.

```text
AI Response
     ↓
Text-to-Speech
     ↓
Student Audio
```

The TTS model used is:

```text
ai4bharat/indic-parler-tts
```

Inference is performed through the Hugging Face inference layer.

This completes the initial multimodal interaction loop:

```text
Student
   ↓
Speech / Text
   ↓
Assistant
   ↓
RAG / CRAG
   ↓
AI Response
   ↓
Text / Speech
   ↓
Student
```

---

# Future Phases

The following phases are part of the project roadmap but are **not included in the current Phase 1–8 implementation**.

## Phase 9 - Monitoring + QoE Evaluation

The next planned phase introduces system monitoring and Quality of Experience evaluation.

Metrics will include:

### AI Metrics

- AI inference latency
- Response characteristics
- Model/inference metadata

### Network Metrics

- Network latency
- Connectivity-related measurements
- Relevant network conditions

### System Metrics

- CPU usage
- Memory usage
- Resource utilization

### Interaction Metrics

- Interaction frequency
- Session information
- Response/interaction outcomes

### Learner Feedback

- Explicit learner feedback
- User experience signals

These measurements will be combined into a unified QoE framework:

```text
QoE =
    Learner Experience
    + AI Quality
    + Network Quality
    + UX Quality
```

---

## Phase 10 - Experience Memory

Experience memory will store historical system experiences in the form:

```text
State
  +
Action
  +
Configuration
  +
QoE Outcome
  +
Reward
```

FAISS may later be used to retrieve similar historical states, while complete experience records will remain persisted in the database.

---

## Phase 11 - Adaptive Intelligence

The adaptive intelligence layer will use historical experiences to select appropriate runtime actions.

```text
Current Runtime State
        ↓
Retrieve Similar Experiences
        ↓
Compare Historical Outcomes
        ↓
Select Best Policy
        ↓
Choose Action
        ↓
Modify Predefined Runtime Parameters
```

The adaptive layer will operate on predefined runtime parameters rather than modifying the system architecture dynamically.

---

## Phase 12 - Hybrid Local-Cloud Routing

The system will eventually support genuine local/cloud model routing.

```text
             Query
               │
               ▼
             Router
          ┌────┴────┐
          ▼         ▼
     Local Model  Cloud Model
       Edge       Hugging Face
          └────┬────┘
               ▼
          AI Response
```

Potential routing factors include:

- Query complexity
- Retrieval quality
- Latency
- Network conditions
- Resource availability
- QoE

---

## Phase 13 - Local Model Hosting

After validating the system with Hugging Face inference, selected models may be hosted locally.

This phase will involve:

- Downloading selected small models
- Local/edge inference
- Replacing selected cloud inference calls
- Measuring local inference latency
- Measuring resource utilization
- Comparing local and cloud execution

This is intentionally deferred until the earlier phases are validated.

---

# Technology Direction

The project is designed around a modular architecture so individual components can be replaced without rewriting the complete system.

Key technologies and concepts include:

- Python
- REST API (FastAPI)
- React and TypeScript web app (Vite)
- Database-backed persistence
- Groq API
- openai/gpt-oss-120b
- YouTube Data API
- Transcript processing
- Text embeddings
- FAISS
- RAG
- CRAG
- AI4Bharat Indic Conformer
- AI4Bharat Indic Parler-TTS
- Environment-based configuration

---

# Configuration

Configuration is loaded from environment variables and optional `.env` values.

API credentials and other secrets must **never be hard-coded**.

Create a `.env` file in the repository root and provide the required credentials.

Example configuration values include:

```text
GROQ_API_KEY=
GROQ_MODEL=openai/gpt-oss-120b
YOUTUBE_API_KEY=
```

The main variables are listed in [frontend/README.md](frontend/README.md#configuration-env-in-the-repository-root).

Settings you may want to change (add the line to `.env`, then restart the app):

| Setting | Values | What it does |
|---|---|---|
| `COACH_MODE` | `rules` (default), `off` | The proactive coach: plan card, suggestions and checks. This is only the default: the coach can be turned on or off for each session on the Start screen |
| `POLICY_ENGINE` | `v1` (default), `v2` | Which adaptive policy decides between the edge and cloud models |
| `APP_PORT`, `LANGFUSE_PORT` | port numbers | Docker Compose ports on this machine (defaults 8501 and 3000) |
| `AUTH_ENABLED` | `true` (default), `false` | Sign-in. `false` makes everyone an admin: only for a server nobody else can reach |
| `AUTH_SECRET`, `AUTH_SESSION_HOURS` | text, number | Signs the sign-in cookie (a random one is created if unset); how long a sign-in lasts (default 12) |

With Docker, restart the app after editing `.env`:

```bash
docker compose up -d --force-recreate app
```

The local models are `gemma3:1b` (answers on this machine) and `nomic-embed-text` (embeddings for retrieval), both run
by Ollama. Cloud answers use Groq.

---

# Run with Docker

Install Docker Desktop and put your `.env` file in the project folder (see Configuration above). Then, in PowerShell
or bash, from the project folder:

1. **Start everything** (the app and a self-hosted Langfuse). The first build downloads several GB (Python packages
   and the Ollama models). Use `--build` every time you pull new code, or the old version keeps running:

   ```bash
   docker compose up --build -d
   ```

2. **Create the first admin login** (once). It asks for a password:

   ```bash
   docker compose exec app python scripts/create_user.py admin teacher
   ```

3. **Open the app** at http://localhost:8501 and sign in as `teacher`. More logins: see "Sign-in and accounts" below.

4. **Stop it** (your data is kept):

   ```bash
   docker compose down
   ```

Langfuse is at http://localhost:3000, login `admin@example.com` / `qoe-local-admin`. Its project is created with the
keys in `.env`. If a port is already taken, add `APP_PORT=8601` or `LANGFUSE_PORT=3100` (any free number) to `.env`
and run step 1 again. The passwords in `docker-compose.yml` are local-only defaults: do not expose these ports to a
network.

### Without Langfuse (one container)

```bash
docker build -t qoe-assistant .
docker run --init --name qoe-assistant -p 127.0.0.1:8501:8501 -v "${PWD}/.env:/app/.env:ro" -v qoe-data:/app/data qoe-assistant
docker exec -it qoe-assistant python scripts/create_user.py admin teacher    # in a second terminal
```

Learner data is kept in the `qoe-data` volume. The local model runs on the CPU. Speech models download on first use.
The image builds the React web app and serves it, with its API, from one server on port 8501.

### For remote testers

[docker-compose.study.yml](docker-compose.study.yml) runs the app with sign-in on, a public https address through a
Cloudflare tunnel, and no Langfuse. The steps are in the comment at the top of that file.

---

# Ports

| What | Address | Notes |
|---|---|---|
| App (Docker Compose) | http://localhost:8501 | `APP_PORT` in `.env` changes it |
| Langfuse (Docker Compose) | http://localhost:3000 | `LANGFUSE_PORT` in `.env` changes it |
| API reference | `/docs` on the app address | admins only |
| App without Docker | http://localhost:8501 | see Local Setup |
| UI development server | http://localhost:5173 | forwards `/api` to port 8501 |
| Remote testers | the https address in `docker compose -f docker-compose.study.yml logs tunnel` | sign-in required; the address changes on every restart |

Everything except the remote-tester address is reachable from this machine only.

---

# Sign-in and accounts

Everyone signs in. There are two roles:

| Role | Can open |
|---|---|
| **Admin** (teacher) | Every page, the learner list, the **Research data** page (every session with QoE, SRE, scores, coach on/off and survey answers, plus a CSV download) and the API reference (`/docs`) |
| **Student** | Only the learning session, their own profile and their own history |

Accounts are made with `scripts/create_user.py`. With Docker, run it as
`docker compose exec app python scripts/create_user.py …` (or `docker exec -it qoe-assistant python scripts/create_user.py …`
for the one-container run). Without Docker, run `python scripts/create_user.py …` from the project folder.

| To do this | Arguments |
|---|---|
| Create an admin | `admin teacher` |
| Create a student, with the name teachers see | `student student1 --name "Sam"` |
| Create many students with random passwords | `students P01 P02 P03 --passwords-out data/study_logins.csv` |
| Set a new password | `password student1` |
| Disable or enable a login | `disable student1` or `enable student1` |
| List logins with their learner IDs | `list` |

Rules:

- A username has 3 to 64 characters (letters, digits, `.`, `_`, `-`) and is stored in lower case.
- A password has at least 8 characters. It is asked for at a hidden prompt, which keeps it out of the shell history.
  Avoid the `--password` option for that reason.
- `--name` is the display name teachers see. It is not the login. (`students` uses each username as the name.)
- The `students` command writes the random passwords to the CSV file you name, and refuses to overwrite one. Never
  commit that file; give each student only their own password.
- A password can't be read back, only replaced with `password <username>`.
- Five wrong passwords lock that username for five minutes. A sign-in lasts 12 hours.
- To find a student's ID, sign in as an admin, choose the student in the sidebar and open **Learner profile**, or run
  `list`.
- To run without sign-in on a machine only you use, set `AUTH_ENABLED=false` in `.env`.

---

# Local Setup

The web interface is a React app (`frontend/`). One Python server (`webapi/`) serves it and the JSON API under
`/api`. You need Python 3.13 and Node.js 22.

Run these from the repository root:

```bash
# one-time setup
python -m pip install -r requirements.txt
python -m pip install -r requirements-speech.txt    # optional: ask by voice, read answers aloud
npm --prefix frontend install
ollama pull gemma3:1b          # needs Ollama (https://ollama.com): the local model
ollama pull nomic-embed-text   # and the embeddings that retrieval uses by default

# first admin login (once; asks for a password)
python scripts/create_user.py admin teacher

# build the web app, then start the server
npm --prefix frontend run build
python -m uvicorn webapi.main:app --host 127.0.0.1 --port 8501
```

Open http://localhost:8501 and sign in as `teacher` (or set `AUTH_ENABLED=false` in `.env` to skip sign-in on a
machine only you use). See [frontend/README.md](frontend/README.md) for the development server, an offline demo
without API keys or models, and the list of pages.

Run the test suite:

```bash
python -m pytest
```

---

# Testing

The project uses automated tests to validate individual phases while preserving previously implemented functionality.

Testing covers areas such as:

- Database and model behavior
- Learner/session relationships
- API validation
- Assistant interactions
- LLM provider behavior
- Interaction persistence
- Personalization
- Resource recommendation
- YouTube provider behavior
- Knowledge preparation
- Retrieval
- CRAG behavior
- Speech-to-text
- Text-to-speech
- Error handling
- Ownership and data isolation

The complete test suite should be run after implementing each phase:

```bash
pytest
```

Existing tests should continue to pass as new functionality is added.

---

# Architecture Principles

The implementation follows these principles:

### Modular Services

Business logic is separated into appropriate service layers rather than being placed directly in API routes.

### Provider Isolation

External AI and platform integrations are isolated behind provider interfaces where appropriate.

Examples include:

- Hugging Face inference
- YouTube Data API
- STT
- TTS

This allows implementations to be replaced without changing the core application workflow.

### Incremental Development

Each phase introduces only the functionality required for that stage of the roadmap.

Future components are not implemented prematurely.

### Data Ownership and Isolation

Learner data is accessed through the existing learner and learning-session relationships.

One learner must not be able to access another learner's educational or interaction data.

### Configuration Through Environment Variables

Credentials and environment-specific configuration are externalized.

Secrets are never committed to source control.

### Extensibility

The architecture is designed so that later phases can extend the existing system rather than requiring a complete rewrite.

---

# Deferred Functionality

The following functionality is intentionally deferred to later phases:

- Monitoring dashboards
- QoE calculation and evaluation
- Experience memory
- Reward calculation
- Adaptive intelligence
- Policy selection
- Hybrid local/cloud routing
- Local model hosting
- Advanced runtime adaptation

These components should only be introduced in their corresponding roadmap phases.

---

# Documentation

The repository contains additional architecture and implementation documentation.

### `ARCHITECTURE.md`

Contains the intended system architecture, component boundaries, data flow, and phase roadmap.

### `IMPLEMENTATION_STATUS.md`

Tracks the actual implementation status of each project phase, including completed functionality and deferred work.

Both documents should be kept synchronized with the implementation as new phases are completed.

---

# Development Roadmap

```text
Phase 1
Foundation
    ↓
Phase 2
Basic Text Assistant
    ↓
Phase 3
Personalization
    ↓
Phase 4
YouTube Recommendations
    ↓
Phase 5
Knowledge Preparation + RAG
    ↓
Phase 6
CRAG
    ↓
Phase 7
STT
    ↓
Phase 8
TTS
    ↓
Phase 9
Monitoring + QoE
    ↓
Phase 10
Experience Memory
    ↓
Phase 11
Adaptive Intelligence
    ↓
Phase 12
Hybrid Local-Cloud Routing
    ↓
Phase 13
Local Model Hosting
```

---

# Project Vision

The final system is intended to evolve into a **QoE-aware self-adaptive hybrid edge-cloud educational assistant** capable of:

1. Understanding learner input through text and speech.
2. Personalizing educational responses.
3. Recommending relevant educational resources.
4. Building a knowledge base from educational content.
5. Providing grounded answers through RAG and improved retrieval.
6. Supporting multilingual speech interaction.
7. Measuring AI, network, system, and learner experience.
8. Learning from historical system experiences.
9. Selecting better runtime actions based on observed outcomes.
10. Eventually routing workloads between local edge models and cloud models based on runtime conditions.

The implementation follows the principle:

> **Build the basic pipeline first → add personalization and educational content → build RAG → add voice → measure QoE → store experiences → make the system adaptive → introduce genuine local/cloud routing → finally enable local model hosting.**
