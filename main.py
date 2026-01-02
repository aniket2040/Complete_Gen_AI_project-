import streamlit as st
from PIL import Image
import os
from streamlit_option_menu import option_menu
from Gemin_utils import load_model, gemini_pro_response, gemini_vision_model, embed_text


st.set_page_config(
    page_title="AI Multi-feature ChatAI", 
    layout="centered", 
    page_icon="🧠"
)


with st.sidebar:
    selected = option_menu(
        menu_title="Main Menu",
        options=["Chat Bot", "Vision Model", "Text Embedding", "Gemini Pro Chat"],
        icons=["house", "image", "vector-pen", "chat-dots"],
        menu_icon="robot",
        default_index=0,
    )

def translate_role_for_streamlit(user_role):
    if user_role == "model":
        return "assistant"
    else:
        return "user_role"
    

if selected == "Chat Bot":
    st.title("💬 Chat Bot using Gemini Model")
    model = load_model("gemini-3-flash-preview")
    user_input = st.text_input("Enter your message:")
    
    if "chat_session" not in st.session_state:  # Renamed for clarity
        st.session_state.chat_session = model.start_chat(history=[])
        
    st.title("Robot Chat")
    
    for message in st.session_state.chat_session.history:
        with st.chat_message(translate_role_for_streamlit(message.role)):
            st.markdown(message.parts[0].text)

    # Input field for user's message
    user_prompt = st.chat_input("Ask Gemini-Pro...")  # Renamed for clarity
    if user_prompt:
        # Add user's message to chat and display it
        st.chat_message("user").markdown(user_prompt)

        # Send user's message to Gemini-Pro and get the response
        gemini_response = st.session_state.chat_session.send_message(user_prompt)  # Renamed for clarity

        # Display Gemini-Pro's response
        with st.chat_message("assistant"):
            st.markdown(gemini_response.text)
            
            
# Image captioning page
if selected == "Vision Model":

    st.title("📷 Snap Narrate")

    uploaded_image = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

    if st.button("Generate Caption"):
        image = Image.open(uploaded_image)

        col1, col2 = st.columns(2)

        with col1:
            resized_img = image.resize((800, 500))
            st.image(resized_img)

        default_prompt = "write a short caption for this image"  # change this prompt as per your requirement

        # get the caption of the image from the gemini-pro-vision LLM
        caption = gemini_vision_model(default_prompt, image)

        with col2:
            st.info(caption)


# text embedding model
if selected == "Text Embedding":

    st.title("🔡 Embed Text")

    # text box to enter prompt
    user_prompt = st.text_area(label='', placeholder="Enter the text to get embeddings")

    if st.button("Get Response"):
        response = embed_text(user_prompt)
        st.markdown(response)


# text embedding model
if selected == "Gemini Pro Chat":

    st.title("❓ Ask me a question")

    # text box to enter prompt
    user_prompt = st.text_area(label='', placeholder="Ask me anything...")

    if st.button("Get Response"):
        response = gemini_pro_response(user_prompt)
        st.markdown(response)