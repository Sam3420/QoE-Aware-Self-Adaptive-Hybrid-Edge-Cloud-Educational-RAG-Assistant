# Web app (React)

The learner interface: a React + TypeScript app (built with Vite) in this folder, and the Python server in
[`webapi/`](../webapi/) that it talks to. Every button runs real backend code: the LangGraph agent, FAISS/CRAG
retrieval, the app database, monitoring and speech. When a component is unavailable, the app shows the real error
instead of output.

## Run it

Docker is the shortest way (see the main [README](../README.md#run-with-docker)). To run it directly you need
Python 3.13 and Node.js 22. All commands run from the **repository root**: the server resolves `.env` and `data/`
against it.

```powershell
# one-time setup
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -r requirements-speech.txt   # optional: ask by voice, read answers aloud
npm --prefix frontend install

# build the app, then start the one server
npm --prefix frontend run build
.venv\Scripts\python -m uvicorn webapi.main:app --host 127.0.0.1 --port 8501
```

Open http://localhost:8501. The API's interactive reference is at http://localhost:8501/docs. The database tables
and policies are created on first start; no separate initialisation command is needed.

Use `python -m …` rather than `.venv\Scripts\uvicorn.exe`: Windows Smart App Control can block pip-generated
launchers ("Permission denied"), while python.exe is signed.

### While changing the UI

```powershell
# terminal 1: the server
.venv\Scripts\python -m uvicorn webapi.main:app --host 127.0.0.1 --port 8501
# terminal 2: Vite with hot reload on http://localhost:5173 (it forwards /api to port 8501)
npm --prefix frontend run dev
```

`npm --prefix frontend run typecheck` checks the types. `run build` does that too and writes `frontend/dist/`, which
the server serves.

### Offline demo (no models, no API keys, no network)

```powershell
npm --prefix frontend run build
.venv\Scripts\python -m tests.fake_web      # http://127.0.0.1:8765 (set PORT to change it)
```

It runs the real agent graph on fake retrieval, LLM, YouTube and speech services, with a temporary database. Nothing
is written to `data/`.

### Local LLM and embeddings (Ollama)

The agent's local route and its default embedder use [Ollama](https://ollama.com):

```powershell
ollama pull gemma3:1b          # local (edge) LLM route
ollama pull nomic-embed-text   # embeddings for FAISS retrieval
```

## How it connects to the backend

One server (`webapi.main`) serves the built app at `/` and JSON under `/api`.

| Screen needs | API | Backend code |
|---|---|---|
| Learning sessions: start, read, answer each step; answers stream as they are written | `/api/agent-sessions…` | `agent/runner.py` `SessionRunner`, through `webapi/backend.py` |
| Text questions outside the agent | `/api/sessions/{id}/interactions/text-question` | the existing route in `app/api/routes/interactions.py` |
| Video recommendations and feedback | `/api/learners/{id}/recommendations`, `/api/recommendations/…` | the existing routes in `app/api/routes/recommendations.py` |
| Learners, personalization, mastery, history | `/api/learners…` | `webapi/data.py` (app database) |
| Status, settings, topics, indexes, retrieval, monitoring, adaptation memory | `/api/status`, `/api/config`, `/api/topics…`, `/api/retrieve`, `/api/monitoring/measure`, `/api/adaptation` | `webapi/routes/system.py` |
| Ask by voice, read aloud | `/api/speech/stt`, `/api/speech/tts` | `services/speech` |

Rules the server enforces:

- **No answers before submit.** The agent state holds the answer keys, so only the fields listed in
  `webapi/views.py` are sent to the browser, and test questions are sent without their answers.
- **No double submits.** A reply says which step it answers. If the session has moved on, it is refused.
- **No secrets.** `/api/config` reports whether a key is set, never its value.
- **Sign-in with two roles** (`webapi/auth.py`, on by default). An **admin** sees every page and API. A **student**
  is tied to one learner and sees only the learning session, their profile and their history; the server refuses
  every other call (403) and every call about another learner or another learner's session. The API docs (`/docs`)
  are for admins only. Create logins with `scripts/create_user.py` (see below). `AUTH_ENABLED=false` turns sign-in
  off (everyone is an admin): only for a server reachable from this machine alone.

### Logins

```powershell
.venv\Scripts\python scripts\create_user.py admin teacher                 # prompts for a password
.venv\Scripts\python scripts\create_user.py students P01 P02 P03 --passwords-out data\study_logins.csv
.venv\Scripts\python scripts\create_user.py list                          # also: password / disable / enable
```

Passwords are stored as salted scrypt hashes; the session is an HttpOnly cookie signed with `AUTH_SECRET` (or a
random secret created once in `data/auth_secret`), valid for `AUTH_SESSION_HOURS` (12). Five wrong passwords lock
that username for five minutes. To let remote testers in, see `docker-compose.study.yml` (HTTPS tunnel included).

## Configuration (`.env` in the repository root)

| Variable | Used by | Notes |
|---|---|---|
| `GROQ_API_KEY` | Agent cloud route, question generation, text assistant | **Required for any cloud LLM** (Groq). |
| `GROQ_MODEL` / `LLM_MODEL_ID` | Agent cloud route and questions / text assistant | default `openai/gpt-oss-120b`; the text assistant uses `GROQ_MODEL` unless `LLM_MODEL_ID` is set |
| `LOCAL_LLM_MODEL`, `OLLAMA_BASE_URL` | Agent local route | default `gemma3:1b`, `http://127.0.0.1:11434` |
| `EMBEDDING_BACKEND` | Retrieval, index building | `ollama` (default, needs Ollama and `nomic-embed-text`) or `hashing` (model-free; see the limitation below) |
| `DATABASE_PATH` / `DATABASE_URL` | Server | default `data/app.db` |
| `YOUTUBE_API_KEY` | Video recommendations | YouTube Data API v3 key; see [docs/recommendations.md](../docs/recommendations.md) |
| `HF_TOKEN` | Speech-to-text model download | Only to download the gated SraVaani model; no LLM runs on Hugging Face. |
| `AUTH_ENABLED`, `AUTH_SECRET`, `AUTH_SESSION_HOURS` | Sign-in | default `true`, a generated secret in `data/auth_secret`, `12` |

Restart the server after editing `.env`; settings are read once at startup.

## Pages

| Page | Address | What it does |
|---|---|---|
| Dashboard | `/dashboard` | Server, database, LLM route and index status; activity counts |
| Learning session | `/session` | The full agent loop: topic, warmup test, video choice, chat, wrapup test, summary. Each step is a real graph interrupt. Each answer has a technical-details panel |
| Quick ask | `/quick-ask` | The text assistant. The conversation is read back from the `interactions` table, including failed attempts |
| Learner profile | `/profile` | Personalization fields and test history |
| Knowledge & retrieval | `/knowledge` | Index status, build and rebuild, transcript upload, retrieval explorer |
| Video recommendations | `/videos` | YouTube search ranked on transcript evidence, with feedback buttons and outcomes. Needs `YOUTUBE_API_KEY` |
| Monitoring | `/monitoring` | CPU, memory and round-trip time on demand; route health; recorded latencies |
| Adaptation & memory | `/adaptation` | The policy catalogue, the current decision and stored experiences |
| History | `/history` | Every session of the learner. Unfinished agent sessions can be continued |
| System capabilities | `/capabilities` | What is implemented, with the file that shows each |
| Research data | `/research` | Admins only. One row per session (coach on/off, warmup/wrapup, gain, QoE, SRE, reward, answer times, survey), coach on vs off means, each participant's progress, and a CSV download |

The learner and session ids are kept in the address and in the browser's local storage, so a reload restores the same
session from the database and checkpoints.

## Code layout

```text
src/
  main.tsx, App.tsx     entry point and page switch
  state.tsx             shared state: learner, session, running step (also the small router)
  api.ts, types.ts      calls to the server and the shapes they return
  audio.ts              browser recording to 16 kHz WAV
  components/           shared pieces: chat, tests (mcq), mastery, speech, sidebar, basic UI
  pages/                one file per page; pages/session/ is the learning session
  styles.css            all styling
```

## Known limitations

- **QoE/SRE/reward** are computed by `metrics/` (see [docs/adaptive_policy.md](../docs/adaptive_policy.md)).
  LLM-response, STT and TTS quality have no data source and are reported as unavailable; sentiment and energy are
  labelled estimates.
- **`EMBEDDING_BACKEND=hashing` does not give meaningful retrieval.** Measured on the photosynthesis index, an
  off-topic question ("capital of France", 0.51) outscores on-topic ones ("chlorophyll", 0.10). Use Ollama with
  `nomic-embed-text`: on the same index, on-topic questions scored 0.71–0.82 and off-topic ones 0.47–0.55, against the
  0.65 threshold.
- **Without an LLM**, warmup and wrapup questions cannot be generated. The agent then skips those tests, and answers
  come from the model-free extractive fallback. The app says so on every such answer.
- **Agent Q&A lives in the checkpoints** (`data/checkpoints.db`), not the `interactions` table. Only the text-question
  route writes `interactions`.
- **The microphone** needs the browser's permission, and browsers only allow it on `localhost` or over HTTPS.
