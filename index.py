from langchain_text_splitters import RecursiveCharacterTextSplitter   
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

from data import docs

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=200
    )
chunks = splitter.split_documents(docs)
print("Documents:", len(docs),"Chunks:", len(chunks))

embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = InMemoryVectorStore.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k":3})