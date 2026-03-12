import os
import tempfile
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from .config import OPENAI_API_KEY

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=OPENAI_API_KEY
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.2,
    openai_api_key=OPENAI_API_KEY
)

summary_prompt = ChatPromptTemplate.from_template("""
You are an expert document analyst. Analyze this document and return a
clean, well-structured summary using markdown formatting.

Include:
## 📋 Overview
2-3 sentences describing what this document is about.

## 🔑 Key Points
5 bullet points of the most important information.

## 👥 Who Should Read This
One sentence about the target audience.

Document content:
{text}
""")

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a precise document assistant.
Answer questions using ONLY the document context provided.
If the answer is not in the context, say: "I couldn't find that in the document."
Be concise and cite relevant details from the document.

Document context:
{context}"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

summary_chain = summary_prompt | llm
qa_chain = qa_prompt | llm


def load_and_index_pdf(file_bytes: bytes, filename: str) -> tuple:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        loader = PyMuPDFLoader(tmp_path)
        pages = loader.load()
    finally:
        os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = splitter.split_documents(pages)

    vectorstore = FAISS.from_documents(chunks, embeddings)

    raw_text = " ".join(p.page_content for p in pages)[:4000]
    summary_response = summary_chain.invoke({"text": raw_text})

    metadata = {
        "filename": filename,
        "total_pages": len(pages),
        "total_chunks": len(chunks),
    }

    return vectorstore, summary_response.content, metadata


def answer_question(
    question: str,
    chat_history: list,
    vectorstore,
    context: str
) -> str:
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 15, "lambda_mult": 0.7}
    )
    docs = retriever.invoke(question)
    retrieved_context = "\n\n".join(doc.page_content for doc in docs)

    full_context = f"Document Summary:\n{context}\n\nRelevant Sections:\n{retrieved_context}"

    messages = []
    for msg in chat_history:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        else:
            messages.append(AIMessage(content=msg["content"]))

    response = qa_chain.invoke({
        "context": full_context,
        "chat_history": messages,
        "question": question
    })

    return response.content