# RAG-based Chatbot with Streamlit UI

This project implements a Retrieval-Augmented Generation (RAG) based chatbot that answers questions grounded in a document containing various **eBay policies and guidelines**. It uses a custom RAG pipeline built using FAISS for retrieval, a Sentence Transformer for embedding, and a T5 model for generation. The chatbot interface is built using Streamlit and supports response streaming.


====================
✅ FEATURES
====================
- Text chunking and preprocessing using SentenceTransformers
- Relevant chunk retrieval using FAISS vector similarity search
- Natural language answer generation using flan-t5-base model
- Chat interface built using Streamlit
- End-to-end implementation of the RAG pipeline

====================
🧪 HOW TO RUN THE PROJECT
====================

1. Install Dependencies

Make sure you're inside your Python virtual environment (like amlgo-env if created). Then run:

    pip install -r requirements.txt

2. Run the Chatbot App

Ensure that the required files (index.faiss and chunk_texts.pkl) are present in the vectordb/ folder.

Then run the Streamlit app:

    streamlit run streamlit_app.py

Once started, you'll get a local URL in the terminal. Click the link to open the chatbot interface in your browser.

====================
🗂️ PROJECT STRUCTURE
====================

Amlgo-Task/
├── data/ 
│   ├── AI Training Document  
├── chunks/                   # Text chunks from document  
├── vectordb/                 # FAISS index + pickle file  
│   ├── index.faiss  
│   └── chunk_texts.pkl 
├── notebooks/  
│   ├── Notebook1_Preprocessing(Cleaning_+_Chunking)         # Notebook to preprocess & chunk document  
│   ├── Notebook2_Embeddings+VectorStore                     # Notebook to generate FAISS index 
│   └── Notebook3_RAGPipeline                                # Notebook for RAG pipeline testing 
├── streamlit_app.py          # Final chatbot app (with full pipeline)  
├── requirements.txt          # Python dependencies  
└── README.md                 # This file  

====================
🎥 DEMO
====================

- **📽️ Video:** (https://drive.google.com/file/d/1sHLAm0_PBeKO43ZFIOrdnbK1rS12A2aa/view?usp=sharing)
- **📁 GitHub Repository:** [Insert your GitHub repo link here]

====================
🧠 RAG PIPELINE OVERVIEW
====================

1. Chunking: The PDF document is split into small, meaningful text chunks using NLTK and saved to disk.  
2. Vector Store: Each chunk is converted into an embedding using SentenceTransformers (all-MiniLM-L6-v2) and stored in a FAISS index.  
3. Retrieval: When a user asks a question, the top relevant chunks are retrieved from FAISS based on semantic similarity.  
4. Generation: Retrieved chunks + query are passed to a HuggingFace model (flan-t5-base) to generate the final answer.  
5. UI: The full pipeline is wrapped in a clean Streamlit chatbot interface.  

====================
🧪 SAMPLE QUESTIONS TO TRY
====================

> These are based on the eBay document used for training:

- How does eBay handle duplicate listings or search visibility?  
- What are the requirements for listing an item?  
- What happens if a listing violates a policy?  
- Can I use metatags or external URLs in my listings?  
- How soon will my listing be visible after posting?

====================
🙋‍♀️ AUTHOR
====================

Suhani Garg  
Email: suhanigarg855@gmail.com  
LinkedIn: https://www.linkedin.com/in/suhani-garg-1441a6228/

====================
⚠️ NOTE
====================

For simplicity, all components of the pipeline (retriever, generator, and controller) are implemented directly inside streamlit_app.py instead of separate modules under /src. The solution is functionally complete and meets the task requirements.
