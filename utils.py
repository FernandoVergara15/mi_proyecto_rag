import os
import streamlit as st # <--- IMPORTANTE: Agregamos esto
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from dotenv import load_dotenv

# Intentar cargar .env (para cuando estás en local)
load_dotenv()

def get_api_key():
    """Obtiene la API Key de manera robusta (Entorno o Streamlit Secrets)."""
    
    # 1. Intentar leer de variable de entorno (Sistema operativo / Hugging Face Secrets)
    api_key = os.getenv("GOOGLE_API_KEY")
    
    # 2. Si falla, intentar leer de los secretos nativos de Streamlit
    if not api_key:
        try:
            api_key = st.secrets["GOOGLE_API_KEY"]
        except:
            pass
            
    # 3. Si sigue sin haber llave, lanzamos el error
    if not api_key:
        raise ValueError("CRÍTICO: No se encontró GOOGLE_API_KEY. Revisa los Secrets en Hugging Face Settings.")
        
    return api_key

def get_embedding_model():
    api_key = get_api_key()
    return GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=api_key
    )

def load_vectorstore(chroma_path):
    if not os.path.exists(chroma_path):
        return None
    
    try:
        embeddings = get_embedding_model()
        vectorstore = Chroma(
            persist_directory=chroma_path,
            embedding_function=embeddings
        )
        return vectorstore
    except Exception as e:
        print(f"Error cargando vectorstore: {e}")
        return None

def get_llm_model():
    api_key = get_api_key()
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
        convert_system_message_to_human=True,
        google_api_key=api_key
    )
    return llm