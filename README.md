# 🛒 Intelligent E-commerce Customer Support System

## Purpose
Customer support teams are often overwhelmed by high ticket volumes, leading to slow response times and inconsistent tone. This project solves that problem by using Large Language Models (LLMs) to instantly triage incoming tickets. 
The system automatically reads a customer's complaint, classifies the issue (e.g., Delivery, Refund), detects their sentiment (e.g., Angry, Frustrated), assigns an urgency score, summarizes the core problem, and drafts an empathetic, ready-to-send response.

## 🛠️ Architecture & Tech Stack
This project is built using **LangChain Expression Language (LCEL)**, which allows us to chain prompts, models, and output parsers seamlessly.
- **LangChain:** Orchestrates the pipeline and enforces strict JSON outputs.
- **Groq (`gpt-oss-120b`):** Provides ultra-fast, low-latency LLM inference.
- **Streamlit:** Delivers a clean, interactive web interface for support agents.

## 🚀 How to Run Locally
1. Clone the repository.
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
