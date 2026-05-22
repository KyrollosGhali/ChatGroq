import streamlit as st
import os
from langchain_groq.chat_models import ChatGroq
from langchain_community.document_loaders import WebBaseLoader
from langchain_classic.embeddings import OllamaEmbeddings
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_community.vectorstores import faiss
from dotenv import load_dotenv
import time
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
if "vector_store" not in st.session_state:
    st.session_state.embeddings = OllamaEmbeddings(model="nomic-embed-text")
    st.session_state.loader = WebBaseLoader("https://en.wikipedia.org/wiki/Artificial_intelligence")
    st.session_state.documents = st.session_state.loader.load()
    st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    st.session_state.final_docs = st.session_state.text_splitter.split_documents(st.session_state.documents)
    st.session_state.vector_store = faiss.FAISS.from_documents(st.session_state.final_docs, st.session_state.embeddings)
st.title("ChatGroq with Streamlit")
llm = ChatGroq(model="Gemma-7b-it", api_key=groq_api_key)
prompt = ChatPromptTemplate.from_template(
    """
    Answer the question based on the following retrieved documents
    please provide a concise and accurate answer.
    <context>
    {context}
    </context>
    Question: {question}
    """
)
documents_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 4})
retrieval_chain = create_retrieval_chain(retriever, documents_chain)
prompt = st.text_input("Ask a question about Artificial Intelligence:")
if prompt:
    start = time.process_time()
    response = retrieval_chain.invoke({"question": prompt})
    end = time.process_time()
    st.write(response)
    st.write(f"Time taken: {end - start:.2f} seconds")
    print("response time:", end - start)
    with st.expander("Retrieved Documents"):
        for doc in retriever.get_relevant_documents(prompt):
            st.write(doc.page_content)
            st.write("-"*50)
            