from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

model1 = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

model2 = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

prompt1 = PromptTemplate(
    template="Generate short and simple notes from the following text:\n{text}",
    input_variables=["text"]
)

prompt2 = PromptTemplate(
    template="Generate 5 short questions from the following text:\n{text}",
    input_variables=["text"]
)

prompt3 = PromptTemplate(
    template="""
Merge the provided notes and questions into a single document.

Notes:
{notes}

Questions:
{questions}
""",
    input_variables=["notes", "questions"]
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    "notes": prompt1 | model1 | parser,
    "questions": prompt2 | model2 | parser
})

merge_chain = prompt3 | model1 | parser

chain = parallel_chain | merge_chain

text = """
The solar system is a vast and fascinating place, filled with planets, moons,
asteroids, and comets. It is centered around the Sun, which provides the
necessary heat and light for life on Earth.

The eight planets in our solar system are divided into two categories:
the inner rocky planets, which include Mercury, Venus, Earth, and Mars,
and the outer gas giants, which include Jupiter, Saturn, Uranus, and Neptune.

Each planet has its own unique characteristics and features. For example,
Jupiter is known for its Great Red Spot, a massive storm that has been raging
for centuries. Saturn is famous for its stunning ring system, composed of ice
and rock particles.

The solar system also contains numerous moons, such as Earth's Moon and
Jupiter's Ganymede, which is the largest moon in the solar system.

Additionally, there are countless asteroids and comets that orbit the Sun,
some of which have even impacted Earth in the past.

Studying the solar system helps scientists understand the origins of our planet
and the potential for life elsewhere in the universe.
"""

result = chain.invoke({"text": text})

print(result)