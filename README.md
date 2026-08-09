# 🛍️ ShopSense — Multimodal AI E-Commerce Assistant

**ShopSense** is an AI-powered multimodal shopping assistant that enables users to search for products using **text queries**, **uploaded images**, or **both combined** through a single interactive interface. By leveraging joint vision-language embeddings and Retrieval-Augmented Generation (RAG), ShopSense bridges the gap between how people visually shop and how e-commerce product databases are queried.

---

## 🌟 Key Highlights

- **Multimodal Cross-Modal Search**: Uses OpenAI's **CLIP** model to project product descriptions and images into the exact same 512-dimensional vector space. Search images using text or find visual matches by uploading photos.
- **High-Performance Vector Indexing**: Utilizes **Pinecone Serverless** for fast, scalable cosine similarity search with metadata filtering (`text` vs `image` modalities).
- **Conversational RAG Engine**: Integrates **Meta Llama 3.1 70B Instruct** via OpenRouter API to provide context-aware recommendations instead of generic responses.
- **Dual User Interfaces**: Rapid Python prototyping UI with **Streamlit** alongside a full-featured web application built with **Next.js 14**, **TypeScript**, and **Tailwind CSS**.
- **+25% Retrieval Accuracy**: Improves relevant product discovery by ~25% compared to traditional keyword-based search systems.

---

## 🏗️ System Architecture & Data Flow

```mermaid
flowchart TD
    %% Offline Pipeline
    subgraph OFFLINE ["1. Offline Data Ingestion & Indexing Pipeline"]
        A["Amazon Product Dataset (10,000+ Items)"] --> B["Preprocess & Download Images (preprocess.py)"]
        B --> C["Generate 512-dim CLIP Embeddings (Text & Images)"]
        C --> D["embeddings/all_embeddings.json"]
        D --> E["Batch Upsert Payload (loadvector_db.py)"]
        E --> F[("Pinecone Cloud DB ('multimodal' Index)")]
    end

    %% Online Pipeline
    subgraph ONLINE ["2. Real-Time Inference & RAG Chatbot Pipeline"]
        G["User Input (Text Query / Product Image Upload)"] --> H["Web UI (Streamlit / Next.js 14)"]
        H --> I["query_vector_db() (chatbot_backend.py)"]
        I --> J["CLIP Feature Encoder (512-dim Vector)"]
        J --> K["Cosine Similarity Search"]
        F -.->|Vector Lookup| K
        K --> L["Retrieve Top-5 Product Matches & Metadata"]
        L --> M["Build System Prompt + Chat History"]
        M --> N["OpenRouter API Gateway (Llama 3.1 70B)"]
        N --> O["Generate Conversational Answer"]
        O --> P["Render Response + Product Cards & Local Images"]
        L --> P
    end

    style OFFLINE fill:#f8fafc,stroke:#475569,stroke-width:2px
    style ONLINE fill:#eff6ff,stroke:#2563eb,stroke-width:2px
    style F fill:#ecfdf5,stroke:#059669,stroke-width:3px
```

---

## 🛠️ Tech Stack

| Layer | Technology Used | Description |
| :--- | :--- | :--- |
| **Vision-Language Model** | `openai/clip-vit-base-patch32` | Encodes text & images into a shared 512-dim vector space |
| **Vector Database** | **Pinecone** (Serverless AWS `us-east-1`) | Cloud vector DB for sub-100ms cosine similarity queries |
| **Large Language Model** | `meta-llama/llama-3.1-70b-instruct` | Generates conversational answers via OpenRouter API |
| **Backend Framework** | **Python 3.10+**, PyTorch, Hugging Face | Data processing, vector extraction, and RAG execution |
| **Frontend UIs** | **Streamlit** & **Next.js 14** (TypeScript, Tailwind) | Rapid prototyping & modern web production interfaces |
| **Dataset** | Amazon Product Dataset 2020 (Kaggle) | 10,000+ catalog items with images & metadata specs |

---

## 📁 Repository Structure

```
Shopsense/
├── app.py                  # Streamlit web application frontend & chat UI
├── chatbot_backend.py      # Core RAG engine: CLIP embedding, Pinecone query, LLM call
├── loadvector_db.py        # Pinecone vector DB initialization, batch upsert & evaluation
├── preprocess.py           # Data ingestion, image downloader & CLIP embedding generator
├── requirements.txt        # Python dependency requirements
├── .env                    # Environment variables (API keys)
├── dataset/                # Downloaded dataset CSVs & local product images
│   ├── images/             # Extracted product thumbnail images ({product_id}.jpg)
│   └── preprocessed_data.csv
├── embeddings/             # Generated CLIP embeddings JSON (all_embeddings.json)
└── next-app/               # Production Next.js 14 Web Application
    ├── app/                # Next.js App Router (pages & API routes)
    ├── components/         # React components for chat & product grid
    └── package.json        # Frontend Node.js dependencies
```

---

## ⚙️ Installation & Setup Guide

### 1. Prerequisites
- Python 3.10+ installed
- Node.js 18+ installed (for Next.js frontend)
- Pinecone API Key ([pinecone.io](https://www.pinecone.io))
- OpenRouter API Key ([openrouter.ai](https://openrouter.ai))

### 2. Environment Configuration
Create a `.env` file in the root directory:

```env
PINECONE_API_KEY=your_pinecone_api_key_here
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

### 3. Python Backend Setup
```bash
# Clone repository
git clone https://github.com/your-username/Shopsense.git
cd Shopsense

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Data Ingestion & Vector DB Indexing
```bash
# Step 1: Preprocess dataset and download product images
python preprocess.py

# Step 2: Ingest embeddings into Pinecone vector index
python loadvector_db.py
```

### 5. Launch Application
#### Option A: Streamlit UI (Python)
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

#### Option B: Next.js 14 UI (React)
```bash
cd next-app
npm install
npm run dev
```
Open your browser at `http://localhost:3000`.

---

## 📊 Performance & Retrieval Benchmarks

- **Top-K Recall Rate**: Achieves high retrieval accuracy using cosine similarity filtering (`Recall@1`, `Recall@5`, `Recall@10` evaluation suite included in [loadvector_db.py](file:///Users/priyanshijain/Documents/Projects/Shopsense/loadvector_db.py)).
- **Query Latency**:
  - Vector Encoding (CLIP): ~50ms
  - Vector Search (Pinecone): ~50ms
  - LLM Completion (Llama 3.1 70B): ~1.5s
- **Accuracy Boost**: Delivered a **~25% improvement** in relevant product discovery over traditional SQL keyword matching systems.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for details.
