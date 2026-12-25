
## Tech stack

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-D71F00?style=for-the-badge&logo=sqlalchemy&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-F55036?style=for-the-badge)
![FAISS](https://img.shields.io/badge/FAISS-0467DF?style=for-the-badge&logo=meta&logoColor=white)
![YouTube API](https://img.shields.io/badge/YouTube_Data_API-FF0000?style=for-the-badge&logo=youtube&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Langfuse](https://img.shields.io/badge/Langfuse-0A0A0A?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

# QoE-Aware Agentic Framework for Adaptive Digital Learning Assistance

- A learning assistant for school science.
- Answers questions from the lesson notes and the video transcript.
- Coaches the learner concept by concept.
- Picks edge (small model on the laptop) or cloud (large model) for each session.
- Keeps answers correct and fast when the network or device gets worse.
- Case study: five Biology chapters of NCERT Class X Science.

---

## What it does

- **Grounded answers (RAG + corrective retrieval):** answers come from the lesson and the video transcript. If the
  retrieved text is weak, the question is rewritten in the lesson's terms and retrieval is retried.
- **Proactive coach:** a warm-up test sets 2–4 concept goals, and after every answer the coach suggests the next step
  (a practice check, another video segment, a review, or the wrap-up test). It can be switched on or off per session.
- **Edge–cloud runtime policies:** five policies (P1–P5) choose the route (edge, cloud or an edge-first cascade) and
  how much context to retrieve.
- **QAPS policy selection:** each session is scored by quality of experience (QoE) and system resource efficiency
  (SRE). The next session's policy is picked from similar past sessions, with no model training. When the cloud
  can't be reached, only edge policies are used.
- **Video recommendations:** YouTube videos with captions, ranked by how well they match the session goals.
- **Research data:** an admin page lists every session with its scores, QoE, SRE, coach setting and survey answers,
  with a CSV download.

---

## Architecture

![Architecture of the QoE-aware agentic framework](docs/arch%20%281%29.png)

The agent drives the coach, retrieval and video recommender; the router answers on the edge or in the cloud
according to the policy chosen by QAPS from the experience memory. The agent graph itself is in
[docs/agent_graph.md](docs/agent_graph.md).

The system runs two loops:

- **Runtime loop:** context → policy → session → QoE and SRE → reward → experience memory → next policy.
- **Learner loop:** warm-up test → goals → coaching → wrap-up test → next session.

---

## Tech stack

| Layer | Technology |
|---|---|
| Web app | React 19, TypeScript, Vite |
| Backend API | Python 3.13, FastAPI |
| Agent | LangGraph (state graph with SQLite checkpoints) |
| Database | SQLite through SQLAlchemy |
| Edge model | `gemma3:1b` on Ollama |
| Cloud models | `openai/gpt-oss-120b` (answers) and `gpt-oss-20b` (grounding check) on Groq |
| Retrieval | `nomic-embed-text` embeddings (Ollama), FAISS index |
| Videos | YouTube Data API v3 and video transcripts |
| Speech (optional) | SraVaani-1.0 or distil-whisper (speech-to-text), Kokoro-82M (text-to-speech) |
| Monitoring | Langfuse (self-hosted), psutil and NVML for CPU, memory, GPU power and energy |
| Deployment | Docker and Docker Compose |
| Tests | pytest |

---

## Quick start (Docker)

You need Docker Desktop and a `.env` file in the project folder:

```text
GROQ_API_KEY=your-groq-key
YOUTUBE_API_KEY=your-youtube-key
POLICY_ENGINE=v2        # QAPS, the selector from the paper (the default, v1, is the baseline selector)
```

Never commit `.env`. More settings are in [frontend/README.md](frontend/README.md#configuration-env-in-the-repository-root).

1. **Start everything** (the app and Langfuse). The first build downloads several GB. Use `--build` again after
   every code change or pull:

   ```bash
   docker compose up --build -d
   ```

2. **Create the admin login** (once; it asks for a password of at least 8 characters):

   ```bash
   docker compose exec app python scripts/create_user.py admin teacher
   ```

3. **Open http://localhost:8501** and sign in as `teacher`.

4. **Stop it** (data is kept): `docker compose down`. Don't add `-v`, which deletes the data.

After editing `.env`, restart the app with `docker compose up -d --force-recreate app`.

### Ports

| What | Address | Change with |
|---|---|---|
| App | http://localhost:8501 | `APP_PORT` in `.env` |
| Langfuse traces | http://localhost:3000 (`admin@example.com` / `qoe-local-admin`) | `LANGFUSE_PORT` in `.env` |
| API reference | http://localhost:8501/docs (admins only) | |
| UI development server | http://localhost:5173 | |

If a port is already taken, set for example `APP_PORT=8601` or `LANGFUSE_PORT=3100` in `.env` and run step 1 again.
Everything is reachable from this machine only. For testers on other machines,
[docker-compose.study.yml](docker-compose.study.yml) adds a public https address; the steps are at the top of that file.

### Logins

There are two roles. **Admins** (teachers) see every page, every learner and the Research data page. **Students** see
only their own sessions, profile and history.

| To do this | Run `docker compose exec app python scripts/create_user.py` with |
|---|---|
| Create an admin | `admin teacher` |
| Create a student | `student student1 --name "Display name"` |
| Create many students with random passwords | `students P01 P02 P03 --passwords-out data/study_logins.csv` |
| Reset a password | `password student1` |
| List logins and learner IDs | `list` |

Usernames have 3–64 characters. Passwords can't be read back, only reset. Never commit the passwords CSV.

### Coach on or off

The coach is chosen per session on the Start screen. To change the default, set `COACH_MODE=rules` (on) or
`COACH_MODE=off` in `.env`.

---

## Run without Docker

You need Python 3.13, Node.js 22 and [Ollama](https://ollama.com). From the project folder:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-speech.txt    # optional: voice input and read-aloud
npm --prefix frontend install
ollama pull gemma3:1b
ollama pull nomic-embed-text

python scripts/create_user.py admin teacher         # once
npm --prefix frontend run build
python -m uvicorn webapi.main:app --host 127.0.0.1 --port 8501
```

Open http://localhost:8501. Without Docker the local model can use your GPU; the Docker image runs it on the CPU.
[frontend/README.md](frontend/README.md) covers the development server and an offline demo without API keys.

---

## Results

From the system benchmark on five Biology chapters (real answers and timings, measured and emulated networks,
10,560 replayed sessions) and a pilot with five adult learners (19 completed sessions). Full details are in the paper,
[docs/paper/research_paper.tex](docs/paper/research_paper.tex).

| Finding | Result |
|---|---|
| Answer accuracy on test items | Cloud policies 100%, edge policies about 52–54% |
| Faithfulness of edge answers to the lesson | 0.70 with plain RAG, 0.80 with corrective retrieval |
| Session utility over a changing network | QAPS 0.812, best fixed policy 0.794, hindsight oracle 0.818 |
| QAPS compared with the best fixed policy (P4) | No failed cloud calls, 44% less energy, 74% less regret |
| Learning gain in the pilot (wrap-up minus warm-up) | 0.40 with the coach, 0.00 without it |
| Pilot session rating (1–5) | 3.89 with the coach, 2.10 without it |
| Resource efficiency (SRE) with and without the coach | 0.60 in both |

The pilot is small (five learners, coach order and topics not balanced), so its result is a direction, not a confirmed
effect. The benchmark scripts are in [evaluation/benchmarks/](evaluation/benchmarks/); see its README for how to rerun
them.

---

## Project layout

| Folder | Contents |
|---|---|
| `agent/` | LangGraph agent: nodes, routing, runtime policies, QAPS |
| `app/` | Settings, database models and services (tests, sessions, assistant) |
| `webapi/` | FastAPI server: API routes, sign-in, research export; serves the web app |
| `frontend/` | React web app |
| `services/` | Retrieval, LLM providers, YouTube, speech |
| `metrics/` | QoE, SRE and utility |
| `knowledge_prep/` | Content packages: concepts, test questions, videos per chapter |
| `evaluation/` | Benchmarks, results and review files |
| `scripts/` | Accounts, content loading, downloads |
| `tests/` | pytest suite |
| `docs/` | Design notes, the paper and the report |

---

## Tests

```bash
python -m pytest
```
