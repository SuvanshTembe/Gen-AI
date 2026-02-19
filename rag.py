# ? Injetion
from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path

pdf_path = Path(__file__).parent / "nodejs.pdf"
loader = PyPDFLoader(pdf_path)
docs = loader.load()
# chunking
# text splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,chunk_overlap=200
)

split_docs = text_splitter.split_documents(documents=docs)
# print(docs[45]) -> prints 45th page no

# embeddings(huggingface)
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

# create vector store(qdrant)
from langchain_qdrant import QdrantVectorStore

vector_store = QdrantVectorStore.from_documents(
    documents=split_docs,
    collection_name="embedded_chunks",
    url="http://localhost:6333",
    embedding = embedder,
)
vector_store.add_documents(documents = split_docs)
print("Injection and indexing done")

retreiver =  QdrantVectorStore.from_existing_collection(
    collection_name="embedded_chunks",
    url="http://localhost:6333",
    embedding = embedder,
)
relevant_chunks = retreiver.similarity_search(
     query="What is FS Module ?"
)
# print(relevant_chunks)
SYSTEM_PROMPT = """
You are a helpful AI assistant. Your task is to answer the given question based on the context given.
context:
{relevant_chunks}
Question: {question}
Answer only based on the context above. If the context does not contain the answer, say "I don't know".
"""

# lcel chain
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
load_dotenv()
llm_model = ChatOpenAI(
    model="llama-3.3-70b-versatile",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ.get("GROQ_API_KEY")
)
prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
rag_chain = (
 {"context":retreiver | format_docs,"question":RunnablePassthrough()}
 | prompt
 | llm_model
 | StrOutputParser()
)

# Generation
while True:
    query = input("> ")

    docs = retreiver.similarity_search(query=query, k=4)
    context = format_docs(docs)

    formatted_prompt = prompt.invoke({
        "relevant_chunks": context,
        "question": query
    })

    result = llm_model.invoke(formatted_prompt)

    print(result.content)
