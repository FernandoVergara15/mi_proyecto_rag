import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# 1. Cargar variables de entorno (API Key)
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Error: No se encontró la GOOGLE_API_KEY en el archivo .env")

# Configuración de rutas
DATA_PATH = "./data"
CHROMA_PATH = "./chroma_db"

def load_documents():
    """Carga documentos PDF y TXT desde la carpeta data."""
    documents = []
    
    # Verificar si la carpeta existe
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(f"Carpeta {DATA_PATH} creada. Por favor coloca tus archivos ahí.")
        return []

    # Iterar sobre los archivos en la carpeta
    for filename in os.listdir(DATA_PATH):
        file_path = os.path.join(DATA_PATH, filename)
        
        if filename.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
            documents.extend(loader.load())
            print(f"Cargado PDF: {filename}")
            
        elif filename.endswith(".txt"):
            loader = TextLoader(file_path)
            documents.extend(loader.load())
            print(f"Cargado TXT: {filename}")
            
    return documents

def main():
    print("--- Iniciando proceso de Ingesta ---")
    
    # 1. Cargar Documentos
    documents = load_documents()
    if not documents:
        print("No hay documentos para procesar. Saliendo.")
        return

    # 2. Chunking (Dividir en fragmentos)
    print(f"Dividiendo {len(documents)} documentos en chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,     # Tamaño del fragmento
        chunk_overlap=200,   # Solapamiento para mantener contexto
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Se generaron {len(chunks)} chunks.")

    # 3. Embeddings y Almacenamiento en ChromaDB
    print("Generando embeddings y guardando en ChromaDB (esto puede tardar un poco)...")
    
    # Inicializar modelo de Embeddings de Gemini
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

    # Crear y persistir la base de datos
    # Si la DB ya existe, agrega los documentos nuevos
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    
    print(f"¡Éxito! Base de datos vectorial guardada en {CHROMA_PATH}")

if __name__ == "__main__":
    main()