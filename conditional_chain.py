from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnableBranch


load_dotenv()

model = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)
parser = StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(..., description=" GiveThe sentiment of the review")

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template = 'classify the sentiment of this review as positive, negative, or neutral: \n {review}, {format_instructions}',
    input_variables = ['review'],
    partial_variables={"format_instructions": parser2.get_format_instructions()}
)

prompt2 = PromptTemplate(
    template = 'write an appropriate response to this positive feedback {review}',
    input_variables = ['review']
)
prompt3 = PromptTemplate(
    template = 'write an appropriate response to this negative feedback {review}',
    input_variables = ['review']
)
classification_chain = prompt1 | model | parser2

branch_chain = RunnableBranch(
    (lambda x:x.sentiment == 'positive', prompt2 | model | parser),
    (lambda x:x.sentiment == 'negative', prompt3 | model | parser),
    RunnableLambda(lambda x: "could not find sentiment")
)

chain = classification_chain | branch_chain
result = chain.invoke({"review": "The product is totally shit , im so disappointed!"})

print(result)