import streamlit as st
import os

# --- Page Config ---
st.set_page_config(page_title="Customer Support System", layout="wide")

# --- Custom CSS to make text boxes readable ---
st.markdown("""
    <style>
    /* Force text color to be bright white/light */
    .stTextInput input, .stTextArea textarea {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        opacity: 1 !important;
        font-size: 1rem !important;
    }
    /* Style the labels */
    .stTextInput label, .stTextArea label {
        color: #a0a0a0 !important;
        font-weight: 600 !important;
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

# --- Streamlit UI ---
st.title("🛒 Intelligent E-commerce Customer Support System")

ticket_input = st.text_area("Enter Customer Support Ticket", height=100)

if st.button("Process Ticket", use_container_width=True):
    if not ticket_input.strip():
        st.warning("Please enter a ticket first.")
    else:
        with st.spinner("Processing ticket..."):
            try:
                # Run the chains
                analysis_result = analysis_chain.invoke({"ticket": ticket_input})
                agent_response = response_chain.invoke({"ticket": ticket_input})
                
                # Display the results in the exact layout you had
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.text_input("Classification", value=analysis_result.get("classification", "N/A"))
                with col2:
                    st.text_input("Sentiment", value=analysis_result.get("sentiment", "N/A"))
                with col3:
                    st.text_input("Urgency Score", value=str(analysis_result.get("urgency_score", "N/A")))
                
                st.text_area("One-Sentence Summary", value=analysis_result.get("summary", "N/A"), height=68)
                st.text_area("Agent Response with Tool Execution Output", value=agent_response, height=150)
                
            except Exception as e:
                st.error(f"An error occurred: {e}")
                st.info("If this is a rate limit error, please wait 60 seconds and try again.")
