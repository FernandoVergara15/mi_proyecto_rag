# --- PARCHE PARA HUGGING FACE SPACES (SQLite Fix) ---
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
# ----------------------------------------------------

import streamlit as st
import os
import shutil
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Importamos la gestión segura de claves desde utils
# Asegúrate de que tu utils.py tenga la función get_api_key como la definimos antes
from utils import get_api_key

# --- CONFIGURACIÓN ---
st.set_page_config(page_title="Asistente RAG Borges", layout="wide")
CHROMA_PATH = "./chroma_db"

# --- FUNCIONES DE INGESTA AUTOMÁTICA ---
def initialize_database():
    """
    Busca PDFs en el directorio actual, crea la base de datos y la guarda.
    Se ejecuta solo si no existe la carpeta chroma_db.
    """
    # Buscamos PDFs en el directorio actual (.)
    files = [f for f in os.listdir('.') if f.endswith('.pdf')]
    
    if not files:
        # Si no hay PDFs, devolvemos None para mostrar el error después
        return None
        
    status_text = st.empty()
    progress_bar = st.progress(0)
    status_text.info(f"⚠️ Base de datos nueva. Procesando {len(files)} documentos PDF encontrados...")
    
    documents = []
    # Cargar PDFs
    for i, file in enumerate(files):
        try:
            loader = PyPDFLoader(file)
            documents.extend(loader.load())
        except Exception as e:
            st.warning(f"No se pudo leer {file}: {e}")
        progress_bar.progress((i + 1) / len(files))
    
    if not documents:
        return None

    # Chunking
    status_text.info("Dividiendo texto en fragmentos...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    
    # Embeddings y Guardado
    status_text.info("Generando embeddings (esto tarda unos segundos)...")
    
    api_key = get_api_key() 
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=api_key)
    
    # Limpiar si había algo corrupto
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH) 
        
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    
    status_text.success("✅ ¡Base de datos creada exitosamente!")
    progress_bar.empty()
    return vectorstore

# --- CARGA DE RECURSOS ---
@st.cache_resource
def load_system():
    api_key = get_api_key()
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=api_key)

    # 1. Verificar si existe la DB
    if not os.path.exists(CHROMA_PATH):
        vectorstore = initialize_database()
        # Si después de intentar inicializar sigue siendo None (porque no hubo PDFs)
        if vectorstore is None:
            return None
    else:
        # Cargar la existente
        vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
        
    return vectorstore

# --- INTERFAZ PRINCIPAL ---
st.title("🤖 Asistente RAG con Gemini 2.5")
st.markdown("Este asistente responde preguntas basándose en tus documentos PDF.")

try:
    vectorstore = load_system()
except ValueError as e:
    st.error(str(e))
    st.stop()

if vectorstore is None:
    st.error("❌ Base de datos no encontrada y no hay PDFs para crearla.")
    st.info("👉 Por favor, sube tus archivos .pdf en la pestaña 'Files' y recarga la página.")
    st.stop()

# Configurar LLM
api_key = get_api_key()
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3,
    convert_system_message_to_human=True,
    google_api_key=api_key
)

# Configurar Prompt
template = """
Eres un asistente experto y servicial. Usa el siguiente contexto para responder la pregunta.
Si no sabes la respuesta, di simplemente que no lo sabes.

Contexto:
{context}

Pregunta: {question}

Respuesta:
"""
QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

# Configurar Cadena
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
    return_source_documents=True,
    chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
)

# Historial de Chat
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Escribe tu pregunta..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        msg_placeholder = st.empty()
        msg_placeholder.markdown("⏳ Pensando...")
        
        try:
            result = qa_chain.invoke({"query": prompt})
            answer = result["result"]
            sources = result["source_documents"]
            
            msg_placeholder.markdown(answer)
            
            with st.expander("📚 Ver fuentes"):
                for i, doc in enumerate(sources):
                    st.markdown(f"**Fuente {i+1}:** {os.path.basename(doc.metadata.get('source', 'Doc'))}")
                    st.caption(doc.page_content[:150] + "...")
            
            st.session_state.messages.append({"role": "assistant", "content": answer})
            
        except Exception as e:
            st.error(f"Error: {e}")