from langchain_core.documents import Document
from ragas.testset import TestsetGenerator
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.embeddings import embedding_factory
from openai import OpenAI
from ragas.llms import llm_factory
import os
from app.core.config import get_settings

settings = get_settings()

kg = settings.get_knowledge_graph()

cypher = """Match(n: KGNode) Where n.kind <> "REPOSITORY" Return n.name as name, n.kind as kind, n.summary_purpose as summary_purpose, n.code_snippet as code_snippet;"""

nodes = kg.query(cypher)

# print(f"Retrieved {len(nodes)} nodes from the knowledge graph.")
# for node in nodes:
#     print(node)
#     print(f"Node: {node['name']} - {node['kind']}")

ragas_documents = []   

for node in nodes:
    if node['summary_purpose'] is not None and node['code_snippet'] is not None:
        # Combine summary and code to exceed the token minimum and provide better context
        combined_content = f"Component Name: {node['name']}\nKind: {node['kind']}\nPurpose: {node['summary_purpose']}\n\nCode Snippet:\n{node['code_snippet']}"
        
        doc = Document(
            page_content=combined_content, 
            metadata={
                "summary": node["summary_purpose"], 
                "name": node["name"], 
                "kind": node["kind"]
            }
        )
        ragas_documents.append(doc)

# Setup LLM and Embeddings explicitly for Ragas using OpenRouter and local embeddings
# 1. Initialize the OpenRouter LLM using the modern factory pattern
openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
openrouter_model = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free")

openai_client = OpenAI(
    api_key=openrouter_api_key,
    base_url="https://openrouter.ai/api/v1"
)

# Ragas factory initialization
generator_llm = llm_factory(model=openrouter_model, client=openai_client)

# 2. Initialize HuggingFace embeddings directly from Ragas
embedding_model_name = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2") 
# Quick side-note: Your logs show 'all-mpnet-base-v2' was loaded. Make sure your env variable matches what you want!

generator_embeddings = embedding_factory(provider="huggingface", model=embedding_model_name)

# llm = settings.get_llm()
# embedding = settings.get_embed_model()

# 3. Initialize generator seamlessly without old wrappers
generator = TestsetGenerator(
    llm=generator_llm,
    embedding_model=generator_embeddings
)

# Generate the testset using the nodes
testset = generator.generate_with_langchain_docs(
    ragas_documents, 
    testset_size=10
)
# Export to pandas and save as CSV
testset.to_pandas().to_csv("testset.csv", index=False)