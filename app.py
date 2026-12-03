import streamlit as st
import os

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
st.set_page_config(page_title="Customer Support System", layout="wide")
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
                
                # Display the results in columns
                col1, col2, col3 = st.columns(3)
                col1.text_input("Classification", analysis_result.get("classification", "N/A"), disabled=True)
                col2.text_input("Sentiment", analysis_result.get("sentiment", "N/A"), disabled=True)
                col3.text_input("Urgency Score", str(analysis_result.get("urgency_score", "N/A")), disabled=True)
                
                st.text_area("One-Sentence Summary", analysis_result.get("summary", "N/A"), height=70, disabled=True)
                st.text_area("Agent Response with Tool Execution Output", agent_response, height=150, disabled=True)
                
            except Exception as e:
                st.error(f"An error occurred: {e}")
                st.info("If this is a rate limit error, please wait 60 seconds and try again.")
