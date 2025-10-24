from llama_cpp import Llama

llm = Llama(model_path="models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf", n_ctx=2048)

resposta = llm.create_chat_completion(
    messages=[{"role": "user", "content": "Olá, quem é você?"}]
)

print(resposta["choices"][0]["message"]["content"])
