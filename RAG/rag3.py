import os
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter      
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


PDF_PATH ="python.pdf"
MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_FOLDER = "saved_model"
VECTOR_DB_PATH = "chroma_db_3"



embedding_model = HuggingFaceEmbeddings(
    model_name=MODEL_NAME, 
    cache_folder= MODEL_FOLDER
) 

def read_pdf_into_chunks(PDF_PATH):
    reader = PdfReader(PDF_PATH)
    pages =[]
    for page_number, page in enumerate(reader.pages,start=1):
        text = page.extract_text()
        if text:
            pages.append(Document(page_content=text, metadata={"source": f"page_{page_number}"}))

            splitter= RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=100,
            )

            chunks = splitter.split_documents(pages)
            return chunks

#---------------step3: Create a vector database and store the embeddings
def create_vector_db():
    chunks = read_pdf_into_chunks(PDF_PATH)
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=VECTOR_DB_PATH
    )
    return vector_db

#---------------step4: Load the vector database if it exists, else create a new one


def load_vector_db():
    return Chroma(
        
        persist_directory=VECTOR_DB_PATH,
        embedding_function=embedding_model
    )

if os.path.exists(VECTOR_DB_PATH):
    print("Loading saved embeddings.....")
    vector_db = load_vector_db()
else:
    print("Creating embeddings and saving to disk.....")
    vector_db = create_vector_db()

def get_relevent_info(question,top_k=3):
    #chroma converts the question into vectors and finds closest chunks
    results = vector = vector_db.similarity_search(question, k= top_k)

    texts =[]
    for doc in results:
        texts.append(doc.page_content)
    return texts

#----------------Step5: Create a retriever to get relevant documents based on the question

if __name__ == "__main__":
    print("\nPDF chatbot is ready! Type 'exit' to quit.")
    while True:
        question = input("You :").strip()

        if question.lower() in ["exit", "quit"]:
            print("Exiting the chatbot. Goodbye!")
            break
        if question == "":
            print("Please enter a valid question.")
            continue
        answers = get_relevent_info(question)

        for i, text in enumerate(answers, start=1):
            print(f"\n==================Answer {i}=================")
            print(text)
        print()
            
