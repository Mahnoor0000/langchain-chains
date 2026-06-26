from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

template = PromptTemplate(
    template = 'generate 5 interesting facts about {topic}',
    input_variables = ['topic']
)

parser = StrOutputParser()

chain = template | model | parser
result = chain.invoke({'topic': 'space exploration'})

print(result)

