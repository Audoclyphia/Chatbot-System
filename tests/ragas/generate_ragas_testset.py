from langchain_core.documents import Document
from ragas.testset import TestsetGenerator
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.embeddings import HuggingFaceEmbeddings
from openai import OpenAI
from ragas.llms import llm_factory
import os
from app.core.config import get_settings

settings = get_settings()

kg = settings.get_knowledge_graph()

cypher = """Match(n: KGNode) Where n.kind <> "REPOSITORY" and n.repo_id = "Daniel-Sameh/DanEvent" and n.project_id = "55cdde6b-4950-48a6-9358-ccfe6534507e" Return n.name as name, n.kind as kind, n.summary_purpose as summary_purpose, n.code_snippet as code_snippet;"""

nodes = kg.query(cypher)

# print(f"Retrieved {len(nodes)} nodes from the knowledge graph.")
# for node in nodes:
#     print(node)
#     print(f"Node: {node['name']} - {node['kind']}")

ragas_documents = []   

for node in nodes:
    if node['summary_purpose'] is not None or node['code_snippet'] is not None:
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
# Use a model that supports structured outputs properly
openrouter_model = os.getenv("OPENROUTER_MODEL", "xiaomi/mimo-v2.5")

openai_client = OpenAI(
    api_key=openrouter_api_key,
    base_url="https://openrouter.ai/api/v1"
)

# Ragas factory initialization
generator_llm = llm_factory(model=openrouter_model, client=openai_client)

# 2. Initialize HuggingFace embeddings using modern API
embedding_model_name = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-mpnet-base-v2") 

generator_embeddings = HuggingFaceEmbeddings(model=embedding_model_name)

# llm = settings.get_llm()
# embedding = settings.get_embed_model()

# 3. Initialize generator with better configuration
generator = TestsetGenerator(
    llm=generator_llm,
    embedding_model=generator_embeddings
)

# Generate the testset using the nodes
testset = generator.generate_with_langchain_docs(
    ragas_documents, 
    testset_size=15
)
# Export to pandas and save as CSV
testset.to_pandas().to_csv("testset.csv", index=False)