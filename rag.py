from uuid import uuid4
from dotenv import load_dotenv
from pathlib import Path

from langchain_classic import text_splitter
from langchain_classic.chains import RetrievalQAWithSourcesChain
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.document_loaders.base_o365 import CHUNK_SIZE
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

load_dotenv()

CHUNK_SIZE=1000
EMBEDDING_MODEL="Alibaba-NLP/gte-base-en-v1.5"
VECTORSTORE_DIR=Path(__file__).parent / "resources" / "vectorstore"
COLLECTION_NAME="real_estate"

llm=None
vector_store=None

def initialize_components():
    global llm,vector_store

    if llm is None:
        llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.3,
            max_tokens=500
        )
    if vector_store is None:
        ef=HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL,model_kwargs={"trust_remote_code": True})
        vector_store=Chroma(collection_name=COLLECTION_NAME,embedding_function=ef,persist_directory=VECTORSTORE_DIR)



def process_urls(urls):


    yield ("Initialize components")
    initialize_components()

    vector_store.reset_collection()

    yield ("Load data")
    loader = UnstructuredURLLoader(
        urls=urls,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
        }
    )
    data=loader.load()

    yield ("Split text")
    text_splitter=RecursiveCharacterTextSplitter(separators=["\n\n","\n"," "],chunk_size=CHUNK_SIZE)
    docs=text_splitter.split_documents(data)


    yield ("Add docs to vector DB")
    uuids= [str(uuid4()) for _ in range(len(docs))]
    vector_store.add_documents(docs,ids=uuids)

    yield ("Done adding docs to vector database")

def generate_answer(query):
    if vector_store is None:
        raise RuntimeError("Vector DB not initialized")

    chain=RetrievalQAWithSourcesChain.from_llm(llm=llm,retriever=vector_store.as_retriever())
    results=chain.invoke({"question":query}, return_only_outputs=True)
    sources=results.get("sources","")
    return results['answer'],sources

if __name__=="__main__":
    urls = [
        "https://www.cnbc.com/2024/12/21/how-the-federal-reserves-rate-policy-affects-mortgages.html",
        "https://www.cnbc.com/2024/12/20/why-mortgage-rates-jumped-despite-fed-interest-rate-cut.html"
    ]
    process_urls(urls)
    answers, sources = generate_answer("Tell me what was the 30 year fixed mortagate rate along with the date?")
    print(f"Answers: {answers}")
    print(f"Sources: {sources}")