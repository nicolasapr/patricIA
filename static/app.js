/**
 * patricIA Course Assistant — Frontend WebSocket Client
 * Reactive blue orb + real-time audio streaming
 */

const orb = document.getElementById('orb');
const status = document.getElementById('status');
const transcription = document.getElementById('transcription');
const response = document.getElementById('response');
const audioPlayer = document.getElementById('audio-player');

let ws = null;
let isListening = false;
let audioQueue = [];
let isPlaying = false;

// ── WebSocket Connection ──────────────────────────────

function connect() {
    const protocol = location.protocol === 'https:' ? 'wss' : 'ws';
    ws = new WebSocket(`${protocol}://${location.host}/ws`);

    ws.onopen = () => {
        console.log('WebSocket connected');
        status.textContent = 'Conectado. Pressione Espaço ou clique para falar.';
    };

    ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        handleMessage(msg);
    };

    ws.onclose = () => {
        console.log('WebSocket disconnected, reconnecting...');
        status.textContent = 'Reconectando...';
        setTimeout(connect, 2000);
    };

    ws.onerror = (err) => {
        console.error('WebSocket error:', err);
    };
}

function handleMessage(msg) {
    switch (msg.type) {
        case 'orb_state':
            setOrbState(msg.state);
            break;

        case 'transcription':
            transcription.textContent = msg.text;
            if (msg.final) {
                status.textContent = 'Processando...';
            }
            break;

        case 'llm_response':
            response.textContent = msg.text;
            break;

        case 'audio_chunk':
            audioQueue.push(msg.data);
            playNextAudio();
            break;

        case 'audio_end':
            // Signal that all chunks have been received
            break;

        case 'error':
            status.textContent = `Erro: ${msg.message}`;
            console.error('Server error:', msg.message);
            break;
    }
}

// ── Orb State Management ──────────────────────────────

function setOrbState(state) {
    orb.className = state;  // Replaces all classes with the state name

    const statusMap = {
        idle: 'Pressione Espaço ou clique para falar',
        listening: '🎙️ Ouvindo...',
        thinking: '🧠 Pensando...',
        speaking: '🔊 Falando...',
    };

    status.textContent = statusMap[state] || state;
    isListening = state === 'listening';
}

// ── Audio Playback ────────────────────────────────────

function playNextAudio() {
    if (isPlaying || audioQueue.length === 0) return;

    isPlaying = true;
    const base64 = audioQueue.shift();
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
        bytes[i] = binary.charCodeAt(i);
    }

    const blob = new Blob([bytes], { type: 'audio/wav' });
    const url = URL.createObjectURL(blob);

    audioPlayer.src = url;
    audioPlayer.play().catch(err => console.error('Audio play error:', err));

    audioPlayer.onended = () => {
        URL.revokeObjectURL(url);
        isPlaying = false;
        playNextAudio();  // Play next chunk in queue
    };
}

// ── User Controls ─────────────────────────────────────

function toggleListening() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;

    if (isListening) {
        ws.send(JSON.stringify({ type: 'stop_listening' }));
    } else {
        ws.send(JSON.stringify({ type: 'start_listening' }));
    }
}

function sendTextInput(text) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ type: 'text_input', text }));
}

// ── Event Listeners ───────────────────────────────────

// Spacebar toggle
document.addEventListener('keydown', (e) => {
    if (e.code === 'Space' && e.target === document.body) {
        e.preventDefault();
        toggleListening();
    }
});

// Click on orb
document.getElementById('orb-wrapper').addEventListener('click', toggleListening);

// ── Initialize ────────────────────────────────────────

connect();
