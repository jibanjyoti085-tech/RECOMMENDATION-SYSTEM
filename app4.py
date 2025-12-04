import os
import re
import textract
import streamlit as st
import convertapi
import pickle
import pandas as pd
import nltk
from nltk.corpus import stopwords

# === Setup ===
convertapi.api_credentials = 'secret_E8T8i2pCnu3p9B6h'
UPLOAD_FOLDER = r"C:/Users/Admin/OneDrive/Desktop/g"
RESULTS_CSV = os.path.join(UPLOAD_FOLDER, 'results.csv')

model = pickle.load(open('model.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

category_map = {
    1: "React JS Developer",
    3: "Workday Resume",
    0: "PeopleSoft resume",
    2: "SQL Developer Lightning Insight Resume"
}

# === Text Cleaning ===
def clean(text):
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    return ' '.join(word for word in text.split() if word.lower() not in stop_words)

# === Convert File ===
def convert_file_to_docx(file_path):
    ext = file_path.split('.')[-1].lower()
    output_path = os.path.splitext(file_path)[0] + '.docx'
    if os.path.exists(output_path):
        return output_path
    try:
        result = convertapi.convert('docx', {
            'File': file_path,
            'OcrLanguage': 'en',
            'EnableOcr': 'true'
        }, from_format=ext)
        result.save_files(output_path)
        return output_path
    except Exception as e:
        st.error(f"❌ Conversion failed for {file_path}: {e}")
        return None

# === Streamlit UI ===
st.set_page_config(page_title="Resume Classifier", layout="centered")
st.title("📄 Resume Classification System")

option = st.sidebar.radio("Choose Action", ["Upload & Convert", "Classify DOCX"])

# === Upload & Convert ===
if option == "Upload & Convert":
    uploaded_files = st.file_uploader("Upload DOC, PDF, or DOCX files", type=['pdf', 'doc', 'docx'], accept_multiple_files=True)
    
    if uploaded_files:
        for uploaded_file in uploaded_files:
            ext = uploaded_file.name.split('.')[-1].lower()
            save_path = os.path.join(UPLOAD_FOLDER, uploaded_file.name)

            with open(save_path, 'wb') as f:
                f.write(uploaded_file.read())
            st.success(f"✅ File saved: {uploaded_file.name}")

            if ext == 'docx':
                st.info(f"📄 {uploaded_file.name} is already a DOCX. No conversion needed.")
            else:
                st.info(f"🔄 Converting {uploaded_file.name} to DOCX...")
                converted_path = convert_file_to_docx(save_path)
                if converted_path:
                    st.success(f"✅ Converted and saved as: {os.path.basename(converted_path)}")
                else:
                    st.error(f"❌ Failed to convert {uploaded_file.name}.")

# === Classify DOCX ===
elif option == "Classify DOCX":
    docx_files = [f for f in os.listdir(UPLOAD_FOLDER) if f.endswith('.docx')]
    
    if not docx_files:
        st.warning("⚠️ No DOCX files found in the folder.")
    else:
        selected_file = st.selectbox("Select a DOCX file to classify:", docx_files)

        if st.button("Classify Resume"):
            try:
                file_path = os.path.join(UPLOAD_FOLDER, selected_file)
                text = textract.process(file_path).decode('utf-8')

                st.subheader("📝 Resume Preview")
                st.write(text[:1000] + "...")

                cleaned = clean(text)
                vectorized = tfidf.transform([cleaned])
                prediction = model.predict(vectorized)[0]
                category = category_map.get(prediction, "Unknown")

                st.success(f"🎯 Predicted Resume Category: **{category}**")

                # === Save to CSV ===
                new_row = {
                    'Filename': selected_file,
                    'Predicted Category': category,
                    'Resume Text': text[:5000]  # Optional: limit size
                }

                if os.path.exists(RESULTS_CSV):
                    df_results = pd.read_csv(RESULTS_CSV)
                    df_results = pd.concat([df_results, pd.DataFrame([new_row])], ignore_index=True)
                else:
                    df_results = pd.DataFrame([new_row])

                df_results.to_csv(RESULTS_CSV, index=False)
                st.success(f"📁 Result saved to CSV at: {RESULTS_CSV}")

                # Option to download
                with open(RESULTS_CSV, "rb") as file:
                    st.download_button(
                        label="📥 Download Results CSV",
                        data=file,
                        file_name="resume_results.csv",
                        mime="text/csv"
                    )

            except Exception as e:
                st.error(f"❌ Failed to process {selected_file}: {e}")
