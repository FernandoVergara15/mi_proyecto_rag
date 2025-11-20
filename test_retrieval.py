import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# 1. Cargar entorno
load_dotenv()

CHROMA_PATH = "./chroma_db"

def main():
    # Verificar si existe la base de datos
    if not os.path.exists(CHROMA_PATH):
        print(f"Error: No se encontró la carpeta {CHROMA_PATH}.")
        print("Ejecuta primero 'python ingest_documents.py' para crear la base de datos.")
        return

    print("--- Test de Recuperación (Retrieval) ---")
    
    # 2. Preparar el modelo de embeddings (debe ser EL MISMO que usaste en la ingesta)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

    # 3. Cargar la base de datos existente
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )

    # 4. Bucle para probar preguntas
    while True:
        print("\n" + "="*40)
        query = input("Escribe una pregunta (o 'salir' para terminar): ")
        
        if query.lower() in ['salir', 'exit', 'quit']:
            break

        print(f"\nBuscando documentos relevantes para: '{query}'...")
        
        # Búsqueda de similitud (Trae los 3 chunks más parecidos)
        results = vectorstore.similarity_search_with_score(query, k=3)

        if not results:
            print("No se encontraron resultados relevantes.")
            continue

        print(f"\nEncontrados {len(results)} fragmentos:\n")
        
        for i, (doc, score) in enumerate(results):
            # Nota: En Chroma, un score más bajo suele significar MEJOR similitud (distancia)
            print(f"--- Resultado {i+1} (Score/Distancia: {score:.4f}) ---")
            print(f"Fuente: {doc.metadata.get('source', 'Desconocida')}")
            print(f"Contenido: {doc.page_content[:200]}...") # Mostramos solo los primeros 200 caracteres
            print("-" * 20)

if __name__ == "__main__":
    main()