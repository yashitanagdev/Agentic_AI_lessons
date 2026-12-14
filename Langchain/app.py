import os
from dotenv import load_dotenv

from langchain_community.llms.ollama import Ollama
import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# Set up the chain
load_dotenv()

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT") or "genaiappwithgemini"


# Set up the model
model = Ollama(model="llama3.2:latest")

# Set up the prompt
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Answer the user's question clearly and directly."),
        ("user", "{input}")
    ]
)

#streamlit framework
st.title("Langchain with Ollama Model")
input = st.text_input("Enter your question")

output_parser = StrOutputParser()
chain = prompt | model | output_parser

if input:
    response = chain.invoke({"input": input})
    st.write(response)

