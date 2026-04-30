# 🤖 Jarvis — Course Assistant

Assistente de voz com IA para apresentações de curso. Fale uma pergunta → Jarvis transcreve, busca no material do curso via RAG, gera uma resposta e fala de volta em português brasileiro.

## 🌐 Arquitetura

```
[Browser HTML/JS] ←WebSocket→ [FastAPI Backend]
     │                              │
     │              ┌───────────────┼───────────────┐
     │              │               │               │
     │     [faster-whisper]   [RAG/ChromaDB]  [XTTS v2]
     │         (STT)              (busca)        (TTS)
```

## 📁 Estrutura do Projeto

```
Jarvis/
├── app.py            # FastAPI server + WebSocket pipeline
├── config.py         # Configuração centralizada
├── embedding.py      # Embeddings locais (all-MiniLM-L6-v2)
├── rag.py            # Pipeline RAG com ChromaDB
├── ingest.py         # CLI para ingerir .md no ChromaDB
├── llm.py            # Adapter LLM (OpenRouter / Ollama)
├── stt.py            # STT com faster-whisper
├── tts.py            # TTS com Coqui XTTS v2 (fallback: edge-tts)
├── orb.py            # Gerenciador de estado do orb
├── test_pipeline.py  # Testes de integração
├── requirements.txt  # Dependências Python
├── Dados/            # Coloque seus .md de curso aqui
└── static/
    ├── index.html    # Frontend
    ├── style.css     # Orb azul reativo
    └── app.js        # Cliente WebSocket
```

## 🚀 Setup

### 1. Instalar dependências

```bash
cd ~/Projetos/Jarvis
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configurar variáveis de ambiente

```bash
# LLM (obrigatório para OpenRouter)
export JARVIS_LLM_PROVIDER=openrouter
export JARVIS_LLM_MODEL=anthropic/claude-sonnet-4
export OPENROUTER_API_KEY=sua-chave-aqui

# Ou usar Ollama local
export JARVIS_LLM_PROVIDER=ollama
export JARVIS_LLM_MODEL=llama3
```

### 3. Ingerir material do curso

Coloque arquivos `.md` na pasta `Dados/` e rode:

```bash
python ingest.py --dir Dados/
```

Para resetar e reingerir:

```bash
python ingest.py --dir Dados/ --reset
```

### 4. Iniciar o servidor

```bash
# Com ingest automático
python app.py --ingest

# Sem ingest (se já ingeriu)
python app.py

# Host/port customizados
python app.py --host 0.0.0.0 --port 8000
```

### 5. Abrir no navegador

Acesse: **http://localhost:8000**

## 🎮 Controles

| Ação | Como |
|------|------|
| Iniciar/parar gravação | **Espaço** ou **clique no orb** |
| Digitar pergunta | Via input de texto (se implementado) |

## 🌀 Estados do Orb

| Estado | Visual |
|--------|--------|
| **Idle** | Pulso suave, brilho calmo |
| **Listening** | Brilho intenso, anéis expansivos (ondas) |
| **Thinking** | Gradiente rotativo, rotação rápida |
| **Speaking** | Pulso vertical (boca), sincronizado com áudio |

## ⚙️ Variáveis de Ambiente

| Variável | Default | Descrição |
|----------|---------|-----------|
| `JARVIS_LLM_PROVIDER` | `openrouter` | Provider LLM (`openrouter` ou `ollama`) |
| `JARVIS_LLM_MODEL` | `anthropic/claude-sonnet-4` | Modelo LLM |
| `OPENROUTER_API_KEY` | — | API key do OpenRouter |
| `JARVIS_WHISPER_MODEL` | `base` | Modelo Whisper (`tiny`, `base`, `small`) |
| `JARVIS_TTS_ENGINE` | `xtts` | Engine TTS (`xtts` ou `edge`) |
| `JARVIS_PORT` | `8000` | Porta do servidor |
| `JARVIS_CHUNK_SIZE` | `500` | Tamanho dos chunks RAG |
| `JARVIS_RAG_TOP_K` | `3` | Número de documentos recuperados |

## 🧪 Testes

```bash
python test_pipeline.py
```

## ⚠️ Notas

- **Coqui XTTS v2** requer GPU para latência aceitável. Sem GPU, o fallback `edge-tts` é usado automaticamente.
- **faster-whisper** funciona em CPU com modelo `base`/`tiny` e `compute_type=int8`.
- O projeto NÃO usa LangChain — RAG direto com ChromaDB + sentence-transformers.
- Frontend é 100% vanilla HTML/CSS/JS — sem frameworks.

## 📄 Licença

MIT
