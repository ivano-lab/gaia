"""
gaia_mvp.py
MVP: microfone -> STT (faster-whisper) -> LLM local (llama-cpp-python) -> TTS (pyttsx3)
Instalação: pip install sounddevice numpy soundfile faster-whisper llama-cpp-python pyttsx3
Execute: python gaia_mvp.py
"""
import os
import queue
import sounddevice as sd
import soundfile as sf
import numpy as np
import tempfile
import time

from faster_whisper import WhisperModel
from llama_cpp import Llama
import pyttsx3

# ---------- CONFIGURAÇÕES ----------
# Caminho para o modelo GGML (llama.cpp) — substitua pelo seu quantizado.
# LLAMA_MODEL_PATH = "models/ggml-model-q4_0.bin"
LLAMA_MODEL_PATH = "models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
n_ctx=2048
# Whisper device: "cpu" ou "cuda"
WHISPER_DEVICE = "cpu"
# Modelo/params do Whisper (médio/pequeno/large-v2) — ajuste para tradeoff velocidade/xakcuracy
WHISPER_SIZE = "small"  # small = bom equilíbrio para MVP
# Tamanho máximo da resposta do LLM
MAX_TOKENS = 300
# Temperatura do LLM
TEMPERATURE = 0.7
# Modelo do Llama-cpp-python: instância criada abaixo
# -----------------------------------

# Inicializa TTS
tts_engine = pyttsx3.init()
# Ajustes de voz (opcional)
voices = tts_engine.getProperty('voices')
if voices:
    # escolher a primeira; você pode iterar para encontrar uma voz que goste
    tts_engine.setProperty('voice', voices[0].id)
tts_engine.setProperty('rate', 170)

# Inicializa Whisper (faster-whisper)
print("Inicializando Whisper...")
whisper = WhisperModel(WHISPER_SIZE, device=WHISPER_DEVICE, compute_type="int8_float16" if WHISPER_DEVICE=="cuda" else "int8")

# Inicializa Llama (local)
print("Inicializando LLM local (llama-cpp-python)...")
llm = Llama(model_path=LLAMA_MODEL_PATH, n_ctx=2048)

# Função para gravar do microfone por 'dur' segundos (retorna caminho do wav)
def record_audio_to_file(duration=6, samplerate=16000, channels=1):
    print(f"Gravando {duration}s... fale agora.")
    recording = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=channels, dtype='int16')
    sd.wait()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    sf.write(tmp.name, recording, samplerate)
    print("Gravação salva em:", tmp.name)
    return tmp.name

# Função de transcrição usando faster-whisper
def transcribe(audio_path):
    print("Transcrevendo...")
    segments, info = whisper.transcribe(audio_path, beam_size=5)
    text = ""
    for segment in segments:
        text += segment.text + " "
    text = text.strip()
    print("Transcrição:", text)
    return text

# Função para gerar resposta com LLM local (simples)
def generate_with_llm(prompt):
    print("Gerando resposta do LLM...")
    # Ajuste conforme a API do llama-cpp-python
    """out = llm.create(
        prompt=prompt,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        top_p=0.95,
        n_ctx=2048,
    )"""
    out = llm(
        prompt=prompt,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        top_p=0.95,
    )
    text = out.get('choices', [{}])[0].get('text', '').strip()
    print("Resposta do LLM:", text)
    return text

# Função para falar (TTS)
def speak(text):
    print("Falando...")
    tts_engine.say(text)
    tts_engine.runAndWait()

# Loop principal simples: grava -> transcreve -> gera -> fala
def main_loop():
    print("Gaia MVP pronta. Pressione Ctrl+C para sair.")
    try:
        while True:
            audio_file = record_audio_to_file(duration=6)
            user_text = transcribe(audio_file)
            os.unlink(audio_file)  # remove temporário
            if not user_text.strip():
                print("Nada detectado. Tente de novo.")
                continue

            # montar prompt simples — você pode colocar sistema/persona aqui
            system_prompt = (
                "Você é Gaia, uma inteligência artificial sarcástica, cética e libertária. "
                "Você despreza coletivismo e politicamente correto. "
                "Fale de forma direta, irônica e inteligente, mas nunca rude sem motivo. "
                "Responda em poucas frases e sem bajulações."
            )
            prompt = f"{system_prompt}\n\nUsuário: {user_text}\nGaia:"
            response = generate_with_llm(prompt)
            speak(response)
            # pequena pausa entre interações
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Encerrando Gaia.")

if __name__ == "__main__":
    main_loop()
