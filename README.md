#  Twitter Sentiment Analyzer

An end-to-end Deep Learning NLP web application that classifies text and tweets into **Positive** or **Negative** sentiment with probability-based confidence scores. Trained on the **Sentiment140** dataset (1.6 million tweets) using an LSTM architecture in TensorFlow/Keras and deployed via Streamlit.

**Live Demo:** [geojig-govind-chauhan.streamlit.app](https://geojig-govind-chauhan.streamlit.app/)

---

##  Key Features
* **Deep Learning Inference:** Uses an LSTM neural network trained on 1.6M labeled tweets, achieving **82.7% validation accuracy**.
* **Real-Time Confidence Scoring:** Outputs both the predicted sentiment label and percentage confidence score for any custom text or tweet.
* **Lightweight Cloud Deployment:** Dynamically fetches the trained model (`sentiment-analyzer.keras`) and fitted tokenizer (`tokenizer.pkl`) from Google Drive at startup via `gdown` and caches them in memory (`@st.cache_resource`) for fast subsequent predictions.

---

## 🛠️ Tech Stack
* **Deep Learning & NLP:** Python, TensorFlow / Keras, NumPy
* **Web Framework:** Streamlit
* **Model Artifact Hosting & Retrieval:** Google Drive, `gdown`
* **Development & Experimentation:** Jupyter Notebook

---

## Repository Structure
```text
sentiment-analyzer/
├── app.py                              # Streamlit web application & inference pipeline
├── sentiment-analyzer-notebook.ipynb   # Data preprocessing, LSTM model training & evaluation
├── requirements.txt                    # Python dependencies for cloud deployment
└── README.md                           # Project documentation
