import os 
import streamlit as st
from dotenv import load_dotenv
import google.generativeai as genai
from PIL import Image
load_dotenv()

def get_api_keys():
    """Get API keys from Streamlit secrets or environment variables."""
    import os.path
    secrets_paths = [
        os.path.expanduser("~/.streamlit/secrets.toml"),
        ".streamlit/secrets.toml"
    ]
    secrets_exist = any(os.path.exists(path) for path in secrets_paths)
    
    if secrets_exist:
        try:
            GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
        except KeyError:
            st.error("API keys not found in Streamlit secrets.")
            st.stop()
    else:
        # Fallback to environment variables for local development
        GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
        if not GEMINI_API_KEY:
            st.error("Missing API keys. For local development, create a .env file with GEMINI_API_KEY. For deployment, set them in Streamlit secrets.")
            st.stop()
    return GEMINI_API_KEY


GEMINI_API_KEY = get_api_keys()
genai.configure(api_key=GEMINI_API_KEY)

def load_model(model_name="gemini-3-flash-preview"):
    """Load the specified Gemini model."""
    return genai.GenerativeModel(model_name)



def gemini_vision_model(prompt, image):
    vision_model = genai.GenerativeModel("gemini-vision-preview")
    response = vision_model.genrate_content(
        prompt=prompt,
        images=[Image]
    )
    result = response.generations[0].text
    return result

def embed_text(input_text):
    embedding_model = genai.EmbeddingModel("gemini-embedding-3-large")
    embedding = genai.embed_content(model=embedding_model,
                                    content=input_text,
                                    task_type="retrieval_document")
    embedding_list = embedding["embedding"]
    return embedding_list


def gemini_pro_response(user_prompt):
    gemini_pro_model = genai.GenerativeModel("gemini-pro")
    response = gemini_pro_model.generate_content(user_prompt)
    result = response.text
    return result