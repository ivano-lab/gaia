from llama_cpp import Llama

print("🔹 Iniciando teste do modelo TinyLlama...")

llm = Llama(model_path="models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")

prompt = "Resuma em uma frase o que é a entropia."
output = llm(prompt, max_tokens=50)

print("\n✅ Resposta da Gaia:")
print(output["choices"][0]["text"])
