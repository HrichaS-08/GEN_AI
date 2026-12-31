from common import llm
from index import retriever

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Answer only from the context. If the answer is not available, "
     "say 'I don't know based on the documents.' Mention the source file.\n\n"
     "Context:\n{context}"),
    ("human", "{question}")
])

def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata['source']}] {d.page_content}"
        for d in docs
    )

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

print(rag_chain.invoke(
    "How many books can a student borrow from the library?"
))
print("=============================================")
print("Prompt:", prompt)
print("=============================================")
print(rag_chain.invoke("Who is the Principal"))
print("Prompt:", prompt)