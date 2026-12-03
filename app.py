import streamlit as st
import os
import time

# --- Page Configuration ---
st.set_page_config(
    page_title="SmartSupport AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Custom CSS for a premium look ---
st.markdown("""
    <style>
    /* Main container styling */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    /* Button styling */
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3rem;
        font-weight: 600;
        background-color: #4F46E5;
        color: white;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #4338CA;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3);
    }
    /* Metric card styling */
    [data-testid="stMetricValue"] {
        font-size: 1.8rem;
        color: #1E293B;
    }
    /* Response box styling */
    .response-box {
        background-color: #F8FAFC;
        border-left: 5px solid #4F46E5;
        padding: 1.5rem;
        border-radius: 0 8px 8px 0;
        font-size: 1.1rem;
        color: #334155;
        line-height: 1.6;
        margin-top: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# --- Load Secrets ---
os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

from langchain_groq import ChatGroq
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate

# --- Setup LLM ---
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.1,
    max_tokens=400
)

# --- Setup LangChain ---
json_parser = JsonOutputParser()

analysis_prompt = PromptTemplate(
    template="""You are an intelligent e-commerce customer support system.
Analyze the following ticket.

Ticket: {ticket}

Return ONLY a valid JSON object with exactly these keys:
- "classification" (e.g., Delivery, Refund, Product Issue)
- "sentiment" (e.g., Frustrated, Angry, Neutral)
- "urgency_score" (A number from 1 to 10)
- "summary" (A single, short sentence summarizing the issue)

Format Instructions:
{format_instructions}
""",
    input_variables=["ticket"],
    partial_variables={"format_instructions": json_parser.get_format_instructions()}
)

response_prompt = PromptTemplate.from_template(
    "You are a helpful support agent. Write a polite, empathetic, and concise response (max 3 sentences) to this customer ticket: {ticket}"
)

analysis_chain = analysis_prompt | llm | json_parser
response_chain = response_prompt | llm | StrOutputParser()

# --- UI Layout ---
st.title("🤖 SmartSupport AI")
st.markdown("Automate your e-commerce customer support with LangChain & Groq.")
st.divider()

# Input Section
st.subheader("📥 Incoming Ticket")
ticket_input = st.text_area(
    "Paste the customer's email or support ticket below:",
    height=120,
    placeholder="e.g., I ordered an iPhone 17 Pro Max but received the wrong model. I demand a refund!",
    label_visibility="collapsed"
)

if st.button("✨ Process Ticket", use_container_width=True):
    if not ticket_input.strip():
        st.warning("Please enter a ticket first.")
    else:
        with st.spinner("AI is analyzing the ticket and drafting a response..."):
            try:
                # Run the chains
                analysis_result = analysis_chain.invoke({"ticket": ticket_input})
                agent_response = response_chain.invoke({"ticket": ticket_input})
                
                st.divider()
                
                # Results Section
                st.subheader("📊 Ticket Analysis")
                
                # Using Streamlit Metrics for a dashboard feel
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(label="Classification", value=analysis_result.get('classification', 'N/A'))
                with col2:
                    st.metric(label="Customer Sentiment", value=analysis_result.get('sentiment', 'N/A'))
                with col3:
                    urgency = analysis_result.get('urgency_score', 'N/A')
                    st.metric(label="Urgency Score", value=f"{urgency} / 10")
                
                st.markdown("### 📝 Executive Summary")
                st.info(f"**{analysis_result.get('summary', 'N/A')}**")
                
                st.divider()
                
                # Agent Response Section
                st.subheader("✉️ Suggested Agent Response")
                st.markdown(f'<div class="response-box">{agent_response}</div>', unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"An error occurred: {e}")
                st.info("If this is a rate limit error, please wait 60 seconds and try again.")
