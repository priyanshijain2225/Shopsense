import streamlit as st
from PIL import Image
from chatbot_backend import query_vector_db
import pandas as pd
import os

# Page Config
st.set_page_config(page_title="E-commerce Assistant", layout="wide")

st.title("🛍️ AI Shopping Assistant")
st.markdown("Ask me about products or upload an image to find similar items!")

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Add a welcome message
    st.session_state.messages.append({
        "role": "assistant",
        "content": "Hello! I can help you find products using text or images. What are you looking for today?"
    })

# Sidebar for Image Upload
with st.sidebar:
    st.header("Upload Image")
    uploaded_file = st.file_uploader("Choose a product image", type=["jpg", "png", "jpeg"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        # Display retrieved items if present
        if "items" in message:
            cols = st.columns(3)
            for idx, item in enumerate(message["items"]):
                with cols[idx % 3]:
                    # Construct image path properly
                    img_path = None
                    if item.get("img_idx") is not None:
                         img_path = f"dataset/images/{item['product_id']}_{item['img_idx']}.jpg"
                    elif os.path.exists(f"dataset/images/{item['product_id']}.jpg"):
                         img_path = f"dataset/images/{item['product_id']}.jpg"
                    
                    if img_path and os.path.exists(img_path):
                        st.image(img_path, use_column_width=True)
                    
                    st.caption(f"**{item['title']}**")
                    st.caption(f"{item['description']}")

# Chat Input
if prompt := st.chat_input("Type your query here..."):
    # Display user message
    with st.chat_message("user"):
        st.write(prompt)
    
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Process with Backend
    with st.spinner("Thinking..."):
        # Prepare inputs
        image_input = uploaded_file if uploaded_file else None
        
        # Query Logic
        response_data = query_vector_db(
            text=prompt, 
            image=image_input,
            history=st.session_state.messages
        )
        
        answer = response_data.get("answer", "I couldn't generate an answer.")
        items = response_data.get("retrieved_items", [])
            
        # Display Assistant Response
        with st.chat_message("assistant"):
            st.write(answer)
            if items:
                st.subheader("Found these products:")
                cols = st.columns(3)
                for idx, item in enumerate(items):
                    with cols[idx % 3]:
                        # Try to find the image
                        img_path = None
                        
                        # 1. Try formatted path with index if available
                        if item.get("img_idx") is not None:
                             possible_path = f"dataset/images/{item['product_id']}_{item['img_idx']}.jpg"
                             if os.path.exists(possible_path):
                                 img_path = possible_path
                        
                        # 2. Try default index 0 if not found
                        if not img_path:
                             possible_path = f"dataset/images/{item['product_id']}_0.jpg"
                             if os.path.exists(possible_path):
                                 img_path = possible_path
                                 
                        # 3. Try base product id if not found
                        if not img_path:
                            possible_path = f"dataset/images/{item['product_id']}.jpg"
                            if os.path.exists(possible_path):
                                img_path = possible_path

                        if img_path:
                            st.image(img_path, width=200)
                        else:
                            st.text("No image available")
                            
                        st.caption(f"**{item.get('title', 'Unknown')}**")
                        st.caption(f"{item.get('description', '')}")
        
        # Parse items for session state storage (cleaner structure)
        stored_items = []
        for item in items:
            stored_items.append(item)

        st.session_state.messages.append({
            "role": "assistant", 
            "content": answer,
            "items": stored_items
        })
#This is the main function to run the app lol.