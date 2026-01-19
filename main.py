import os
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.deepseek import DeepSeek
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 1. Setup DeepSeek LLM
# Replace 'your-api-key' with your actual key or set it as an env var
os.environ["DEEPSEEK_API_KEY"] = ""

llm = DeepSeek(
    model="deepseek-chat", 
    api_key=os.environ["DEEPSEEK_API_KEY"]
)

# 2. Setup Embedding Model (Local & Free)
# Using a local embedding model saves costs and is faster for small projects
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.llm = llm

def run_rag_chat():
    # 3. Load documents from the 'data' directory
    if not os.path.exists("./Slides"):
        print("Error: 'Slides' folder not found. Please create it and add documents.")
        return

    documents = SimpleDirectoryReader("./Slides").load_data()
    
    # 4. Create Index (this chunks and embeds your data)
    index = VectorStoreIndex.from_documents(documents)

    # 5. Create Chat Engine
    chat_engine = index.as_chat_engine(chat_mode="context", streaming=True)

    print("\n--- RAG Chatbot Ready! (Type 'exit' to quit) ---")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
            
        response = chat_engine.stream_chat(user_input)
        print("AI: ", end="")
        for token in response.response_gen:
            print(token, end="", flush=True)
        print("\n")

if __name__ == "__main__":
    run_rag_chat()