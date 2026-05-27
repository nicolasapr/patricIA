"""patricIA Course Assistant — FastAPI + WebSocket Pipeline"""

import argparse
import base64
import json
import logging
import asyncio


from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

import config
from orb import PipelineState, orb_manager
from rag import RAGPipeline
from llm import get_adapter
from stt import STTEngine
from tts import get_engine as get_tts_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="patricIA Course Assistant")

# Mount static files
app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")

# Global components (lazy-loaded)
_rag: RAGPipeline | None = None
_stt: STTEngine | None = None


def get_rag() -> RAGPipeline:
    global _rag
    if _rag is None:
        _rag = RAGPipeline()
    return _rag


def get_stt() -> STTEngine:
    global _stt
    if _stt is None:
        _stt = STTEngine()
    return _stt


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the HTML frontend."""
    html_path = config.STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text())


@app.post("/ingest")
async def trigger_ingest():
    """Trigger re-ingestion of the Dados/ directory."""
    rag = get_rag()
    count = rag.ingest_directory()
    return {"status": "ok", "chunks_indexed": count}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """Main WebSocket endpoint for real-time communication."""
    await ws.accept()
    orb_manager.add_connection(ws)
    logger.info("WebSocket client connected")

    # Send current state
    await ws.send_json({"type": "orb_state", "state": orb_manager.current_state.value})

    try:
        while True:
            data = await ws.receive_text()
            message = json.loads(data)
            msg_type = message.get("type")

            if msg_type == "start_listening":
                await handle_start_listening(ws)
            elif msg_type == "stop_listening":
                await handle_stop_listening(ws)
            elif msg_type == "text_input":
                text = message.get("text", "")
                if text:
                    await handle_text_input(ws, text)
            else:
                logger.warning("Unknown message type: %s", msg_type)

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    finally:
        orb_manager.remove_connection(ws)


async def handle_start_listening(ws: WebSocket):
    """Start microphone capture + STT."""
    await orb_manager.set_state(PipelineState.LISTENING)
    stt = get_stt()

    loop = asyncio.get_event_loop()

    def on_partial(text: str):
        """Called from STT thread with partial transcription."""
        asyncio.run_coroutine_threadsafe(
            ws.send_json({"type": "transcription", "text": text, "final": False}),
            loop,
        )

    def on_final(text: str):
        """Called from STT thread with final transcription."""
        asyncio.run_coroutine_threadsafe(
            handle_text_input(ws, text),
            loop,
        )

    stt.start(on_partial=on_partial, on_final=on_final)


async def handle_stop_listening(ws: WebSocket):
    """Stop microphone capture."""
    stt = get_stt()
    stt.stop()
    await orb_manager.set_state(PipelineState.IDLE)


async def handle_text_input(ws: WebSocket, text: str):
    """Process text input through the full pipeline: RAG → LLM → TTS."""
    try:
        # Send transcription
        await ws.send_json({"type": "transcription", "text": text, "final": True})

        # RAG retrieval
        await orb_manager.set_state(PipelineState.THINKING)
        rag = get_rag()
        docs = rag.query(text)
        context = rag.format_context(docs)

        # LLM generation (Streaming)
        llm = get_adapter()
        user_prompt = f"Contexto do curso:\n{context}\n\nPergunta: {text}"

        await orb_manager.set_state(PipelineState.SPEAKING)
        tts = get_tts_engine()

        # Stream LLM output directly to chunker and synthesize
        full_response_text = ""
        sentence_buffer = ""
        import re

        # Regex to split at sentence end marks: . ! ?
        sentence_end_re = re.compile(r'(?<=[.!?])\s+')

        # Start streaming
        for delta in llm.generate(config.SYSTEM_PROMPT, user_prompt, stream=True):
            full_response_text += delta
            sentence_buffer += delta

            # Send text chunks to frontend as they come
            await ws.send_json({"type": "llm_response", "text": full_response_text})

            # Check if sentence_buffer contains a complete sentence
            splits = sentence_end_re.split(sentence_buffer)
            if len(splits) > 1:
                # Synthesize all complete sentences
                for sentence in splits[:-1]:
                    sentence = sentence.strip()
                    if sentence:
                        # Yield control to event loop to synthesize without blocking everything
                        audio_chunk = await asyncio.to_thread(tts.synthesize, sentence)
                        if audio_chunk:
                            encoded = base64.b64encode(audio_chunk).decode("utf-8")
                            await ws.send_json({"type": "audio_chunk", "data": encoded})

                # Keep the remainder in buffer
                sentence_buffer = splits[-1]

        # Synthesize any remaining text
        sentence_buffer = sentence_buffer.strip()
        if sentence_buffer:
            audio_chunk = await asyncio.to_thread(tts.synthesize, sentence_buffer)
            if audio_chunk:
                encoded = base64.b64encode(audio_chunk).decode("utf-8")
                await ws.send_json({"type": "audio_chunk", "data": encoded})

        await ws.send_json({"type": "audio_end"})

    except Exception as e:
        logger.error("Pipeline error: %s", e, exc_info=True)
        await ws.send_json({"type": "error", "message": str(e)})
    finally:
        await orb_manager.set_state(PipelineState.IDLE)


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="patricIA Course Assistant")
    parser.add_argument("--host", default=config.HOST, help="Server host")
    parser.add_argument("--port", type=int, default=config.PORT, help="Server port")
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Ingest Dados/ before starting")
    args = parser.parse_args()

    if args.ingest:
        rag = get_rag()
        count = rag.ingest_directory()
        logger.info("Ingested %d chunks", count)

    logger.info("Starting patricIA on %s:%d", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
