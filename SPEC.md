# patricIA Course Assistant — Implementation Spec

## 1. Summary

A voice-first AI assistant ("patricIA") for course presentations, running locally with a minimal HTML frontend (black background + reactive blue orb). The user speaks → faster-whisper transcribes locally → RAG pipeline (ChromaDB) retrieves relevant course material → LLM (OpenRouter or Ollama) generates an answer → Coqui XTTS v2 speaks the response back in Brazilian Portuguese. The blue orb reacts visually to each pipeline stage (listening, thinking, speaking, idle). All course knowledge comes from markdown files in a `Dados/` directory.

## 2. Goals & Non-Goals

### Goals
- [ ] Voice-driven Q&A about course content via RAG
- [ ] Real-time STT with faster-whisper running locally
- [ ] Natural PT-BR speech output via Coqui XTTS v2
- [ ] LLM provider-agnostic (OpenRouter / Ollama via OpenAI-compatible API)
- [ ] Simple, elegant HTML UI: black background + highly reactive blue orb
- [ ] ChromaDB-powered RAG ingesting markdown files from `Dados/`
- [ ] Modular Python architecture split into focused scripts

### Non-Goals
- General-purpose chatbot (only course-related Q&A)
- Action execution (opening slides, controlling navigation, etc.)
- User authentication or multi-user support
- Mobile-responsive design (desktop presentation use case)
- Cloud deployment (runs locally)
- Fine-tuning or training custom models

## 3. Requirements

### Functional Requirements
- FR-01: The system must capture audio from the default microphone and stream it to faster-whisper for real-time transcription
- FR-02: Transcribed text must be sent to a RAG pipeline that queries ChromaDB for relevant course content
- FR-03: Retrieved context + user question must be sent to an LLM via OpenAI-compatible API (OpenRouter or Ollama)
- FR-04: The LLM response must be converted to speech via Coqui XTTS v2 in Brazilian Portuguese
- FR-05: The generated audio must be streamed back to the browser for playback
- FR-06: The HTML interface must display a reactive blue orb on a black background
- FR-07: The orb must visually react to 4 states: idle (gentle pulse), listening (bright glow + mic wave), thinking (spinning/pulsing faster), speaking (mouth-like pulse synced to audio)
- FR-08: Users must be able to start/stop listening via a click or keyboard shortcut (spacebar)
- FR-09: The RAG pipeline must ingest all `.md` files from the `Dados/` directory on startup
- FR-10: The system must use a system prompt that constrains the LLM to only answer course-related questions
- FR-11: If the user asks something unrelated to the course, the assistant must politely redirect
- FR-12: The backend must serve the HTML frontend and expose WebSocket endpoints for real-time communication

### Non-Functional Requirements
- NFR-01: End-to-end latency (speech → response audio) should be under 5 seconds for short answers
- NFR-02: The system must run entirely locally (STT, TTS, RAG, embeddings) except for the LLM API call
- NFR-03: The architecture must use an adapter pattern for the LLM provider to allow easy switching between OpenRouter and Ollama
- NFR-04: ChromaDB must use local persistent storage (no server mode required)
- NFR-05: The frontend must use WebSocket for bidirectional real-time communication with the backend
- NFR-06: The orb animations must be smooth (60fps CSS animations, no heavy JS)

## 4. Architecture & Design

### System Context
```
[Browser HTML/JS] ←WebSocket→ [Python Backend (FastAPI)]
                                    │
                          ┌─────────┼──────────┐
                          │         │          │
                    [faster-whisper] [RAG]  [XTTS v2]
                          │         │          │
                     [Microphone] [ChromaDB] [Speaker]
                                    │
                              [Dados/*.md]
```

### Component Design

| Component | Responsibility | Script |
|-----------|---------------|--------|
| **app.py** | FastAPI server, WebSocket endpoints, orchestrates the full pipeline | Main entry point |
| **stt.py** | Audio capture + faster-whisper transcription, streams partial results | Speech-to-text |
| **rag.py** | ChromaDB collection management, query/retrieval, context formatting | RAG pipeline |
| **embedding.py** | Embedding model loading + embedding generation for documents and queries | Embedding adapter |
| **llm.py** | OpenAI-compatible API client (adapter pattern for OpenRouter/Ollama) | LLM calls |
| **tts.py** | Coqui XTTS v2 inference, audio streaming back to client | Text-to-speech |
| **orb.py** | State management for orb animations (state enum + WebSocket broadcast) | Orb state |
| **config.py** | Centralized configuration (model paths, API keys, parameters) | Settings |
| **ingest.py** | CLI script to load markdown files from `Dados/` into ChromaDB | Data ingestion |

### Data Model

```python
# ChromaDB collection schema
Collection: "course_content"
  Documents: raw markdown chunks (500 chars, 50 overlap)
  Embeddings: all-MiniLM-L6-v2 (local, fast, multilingual)
  Metadata:
    - source: str (filename)
    - chunk_index: int
    - title: str (first H1 or filename)

# Pipeline state
class PipelineState(Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
```

### API / Interface Contract

**WebSocket endpoint:** `ws://localhost:8000/ws`

Message protocol (JSON):
```json
// Client → Server
{ "type": "start_listening" }
{ "type": "stop_listening" }
{ "type": "text_input", "text": "O que é machine learning?" }

// Server → Client
{ "type": "transcription", "text": "O que é machine learning?", "final": true }
{ "type": "orb_state", "state": "thinking" }
{ "type": "llm_response", "text": "Machine learning é..." }
{ "type": "audio_chunk", "data": "<base64 encoded audio chunk>" }
{ "type": "audio_end" }
{ "type": "error", "message": "..." }
```

**REST endpoints:**
- `GET /` — Serve the HTML frontend
- `POST /ingest` — Trigger re-ingestion of `Dados/` directory

## 5. Implementation Plan

### Task 1: Project Scaffold & Config
- **Files**: `app.py`, `config.py`, `requirements.txt`, `Dados/.gitkeep`
- **Description**: Create the project directory structure at `~/Documents/jarvis-course/`, initialize config.py with all settings (model paths, API keys from env vars, default parameters), create requirements.txt with all dependencies
- **Acceptance Criteria**: `python app.py --help` runs without error, config loads from env vars, `Dados/` directory exists

### Task 2: Embedding Module
- **Files**: `embedding.py`
- **Description**: Implement `EmbeddingEngine` class that loads `all-MiniLM-L6-v2` from sentence-transformers, provides `embed_texts(texts: list[str]) -> list[list[float]]` and `embed_query(text: str) -> list[float]` methods
- **Acceptance Criteria**: Can embed a list of strings and a single query, returns correct dimension vectors (384), works offline after first download

### Task 3: RAG Pipeline
- **Files**: `rag.py`, `ingest.py`
- **Description**: Implement `RAGPipeline` class with ChromaDB persistent client. Methods: `ingest_directory(path)`, `query(question: str, top_k: int = 3) -> list[Document]`, `format_context(docs: list[Document]) -> str`. Implement `ingest.py` as a standalone CLI script. Chunk markdown files with RecursiveCharacterTextSplitter (500 chars, 50 overlap), extract H1 as title metadata
- **Acceptance Criteria**: Ingest 3+ markdown files, query returns relevant chunks, context is formatted with source attribution

### Task 4: LLM Adapter
- **Files**: `llm.py`
- **Description**: Implement `LLMAdapter` class with OpenAI-compatible API client. Constructor takes `provider` ("openrouter" or "ollama"), `model`, `api_key`, `base_url`. Method: `generate(system_prompt: str, user_prompt: str) -> str`. System prompt constrains to course-only answers. Support both streaming and non-streaming
- **Acceptance Criteria**: Can call OpenRouter API and get a response, can call Ollama API and get a response, handles API errors gracefully, system prompt is enforced

### Task 5: STT Module (faster-whisper)
- **Files**: `stt.py`
- **Description**: Implement `STTEngine` class that loads faster-whisper model (base or small), captures audio from microphone via sounddevice, streams audio chunks for transcription. Provides `start()` and `stop()` methods, yields partial and final transcriptions via a callback/async queue. Language set to Portuguese ("pt")
- **Acceptance Criteria**: Captures mic audio, transcribes PT-BR speech with <3s latency, yields partial results during speech and final result on silence

### Task 6: TTS Module (Coqui XTTS v2)
- **Files**: `tts.py`
- **Description**: Implement `TTSEngine` class that loads Coqui XTTS v2 model, provides `synthesize(text: str) -> bytes` returning WAV audio. Language set to "pt" (Brazilian Portuguese). Provide a reference audio clip for voice quality or use default speaker
- **Acceptance Criteria**: Generates audible PT-BR speech from text, output is valid WAV, latency <2s for short sentences on GPU

### Task 7: FastAPI App & WebSocket Pipeline
- **Files**: `app.py`, `orb.py`
- **Description**: Implement FastAPI app with WebSocket endpoint. On `start_listening`: set orb state to LISTENING, start STT. On final transcription: set orb THINKING, run RAG query + LLM generate, set orb SPEAKING, run TTS, stream audio chunks back, set orb IDLE. Implement `orb.py` with `OrbStateManager` that broadcasts state changes via WebSocket. Handle `text_input` for typed questions (skip STT)
- **Acceptance Criteria**: Full pipeline works end-to-end: speak → transcribe → RAG → LLM → TTS → audio plays in browser. Orb state transitions are correct. Typed input also works

### Task 8: HTML Frontend with Reactive Orb
- **Files**: `static/index.html`, `static/style.css`, `static/app.js`
- **Description**: Create single-page HTML with black background and a CSS-animated blue orb. The orb has 4 animation states controlled by CSS classes: `.idle` (gentle pulse, soft glow), `.listening` (brighter glow, expanding rings/wave effect), `.thinking` (faster pulse, rotating gradient), `.speaking` (mouth-like vertical pulse synced feel). WebSocket client in JS receives `orb_state` messages and toggles CSS classes. Also receives `transcription` and `llm_response` text to display. Spacebar = start/stop listening. Click on orb = start/stop listening. Audio playback from base64 chunks. Display transcription and response text below orb (subtle, semi-transparent)
- **Acceptance Criteria**: Orb animates smoothly in all 4 states, spacebar toggles listening, transcription appears as user speaks, response text appears, audio plays through browser speakers

### Task 9: Integration Testing & Polish
- **Files**: `test_pipeline.py`
- **Description**: Write integration tests: (1) embedding → store → query round-trip, (2) RAG query returns relevant context, (3) LLM adapter responds, (4) full mock pipeline (STT→RAG→LLM→TTS). Add sample markdown files in `Dados/` for testing. Add a `README.md` with setup instructions
- **Acceptance Criteria**: All tests pass, README explains how to install deps, set API keys, run ingestion, and start the app

## 6. Testing Plan

- **Unit tests**:
  - `embedding.py`: embed texts, verify dimensions
  - `rag.py`: ingest + query, verify retrieval
  - `llm.py`: mock API call, verify prompt construction
  - `tts.py`: synthesize short text, verify WAV output
  - `stt.py`: transcribe a sample audio file, verify text
- **Integration tests**:
  - Full pipeline: text input → RAG → LLM → TTS → audio
  - WebSocket: client connects, sends message, receives state + response
- **Manual verification**:
  - Open browser, press spacebar, speak a question, hear the answer
  - Ask an off-topic question, verify polite redirect
  - Check orb animations in all 4 states

## 7. Risks & Open Questions

- **Risk 1**: Coqui XTTS v2 is archived (Coqui shut down) → mitigation: model weights still available on HuggingFace, community forks exist. Fallback to edge-tts if XTTS fails
- **Risk 2**: faster-whisper latency on CPU → mitigation: use `tiny` or `base` model on CPU, `small` on GPU. Set `compute_type=int8` for speed
- **Risk 3**: ChromaDB embedding model download on first run → mitigation: show loading progress, cache in `.cache/`
- **Risk 4**: XTTS v2 VRAM conflict with faster-whisper → mitigation: load models on demand, free GPU memory between stages
- **Open question**: Which XTTS v2 speaker voice to use for PT-BR? Default or custom reference audio?

## 8. Agent Instructions

- **Agent**: opencode (default — user has free API) or delegate_task (fallback)
- **Delegation method**: Method A (opencode run) preferred, Method B (delegate_task) fallback
- **Key constraints**:
  - All code must be in Python 3.10+
  - Frontend is vanilla HTML/CSS/JS (no frameworks)
  - LLM integration MUST use OpenAI-compatible API adapter pattern
  - ChromaDB MUST use persistent local storage (not client-server mode)
  - Embedding model MUST be local (sentence-transformers, not API)
  - STT MUST use faster-whisper (not whisper-live, not cloud API)
  - TTS MUST use Coqui XTTS v2 with language="pt"
  - All markdown in `Dados/` is UTF-8 encoded
  - The project directory is `~/Documents/jarvis-course/`
- **Pitfalls**:
  - Coqui XTTS v2 requires GPU for acceptable latency — if no GPU, fall back to edge-tts
  - faster-whisper needs CTranslate2 — install via `pip install faster-whisper`, NOT `pip install ctranslate2` separately
  - ChromaDB persistent client path must be absolute, not relative
  - Do NOT use LangChain — keep the RAG simple with direct ChromaDB + sentence-transformers
  - Do NOT add authentication, multi-user, or cloud deployment features
  - Do NOT use React, Vue, or any JS framework — vanilla only
  - WebSocket messages must be JSON (not binary) except for audio chunks
