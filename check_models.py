import google.generativeai as genai
import os
from dotenv import load_dotenv

# Cargar API Key
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("Error: No tienes API Key en el .env")
else:
    try:
        genai.configure(api_key=api_key)
        
        print(f"--- Modelos disponibles para tu API Key ({api_key[:5]}...) ---")
        print("Buscando modelos que soporten 'generateContent' (Chat)...")
        
        available_models = []
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                print(f"- {m.name}")
                available_models.append(m.name)
        
        if not available_models:
            print("\n⚠️ No se encontraron modelos de chat. Verifica tu API Key o permisos.")
        else:
            print("\n✅ Copia uno de los nombres de arriba (ej: models/gemini-1.5-flash-001) para usar en app.py")

    except Exception as e:
        print(f"Error conectando con Google: {e}")