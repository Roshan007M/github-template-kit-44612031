
import streamlit as st
import base64
from io import BytesIO
from PIL import Image
from groq import Groq
from groq import APIError

st.title("Gen AI: Describe Any Image")

key = st.sidebar.text_input("Groq API Key", type="password")

img = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if img and key:
    st.image(img, width=300)

    client = Groq(api_key=key)

    try:
        available_models = [
            model.id for model in client.models.list().data
            if hasattr(model, "id")
        ]
    except APIError as error:
        st.error(f"Could not load Groq models: {error}")
        st.stop()

    preferred_names = (
        "llama-4-scout",
        "llama-4-maverick",
        "llama-3.2-11b-vision",
        "llama-3.2-90b-vision",
    )
    vision_models = [
        model_id for model_id in available_models
        if any(name in model_id.lower() for name in preferred_names)
    ]
    selectable_models = vision_models or available_models

    if not selectable_models:
        st.error("No Groq models are available for this API key.")
        st.stop()

    model = st.sidebar.selectbox(
        "Vision model",
        selectable_models,
        index=0,
    )

    if st.button("Describe image", type="primary"):
        image = Image.open(img).convert("RGB")
        image.thumbnail((1024, 1024))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=80, optimize=True)
        encoded_image = base64.b64encode(buffer.getvalue()).decode()
        url = f"data:image/jpeg;base64,{encoded_image}"

        try:
            r = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What is in this image? Explain in 2 lines."},
                            {"type": "image_url", "image_url": {"url": url}}
                        ]
                    }
                ]
            )
        except APIError as error:
            st.error(f"Image description failed: {error}")
            st.stop()

        st.success(r.choices[0].message.content)
