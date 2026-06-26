# LangChain Chains

This repository contains simple examples of different types of chains in LangChain. Chains help connect prompts, models, parsers, and other steps together so data can flow from one component to another.

## Files

`simple_chain.py`
Demonstrates a basic chain where a prompt is passed to the model and the output is parsed as a string.

`sequential_chain.py`
Shows how to run multiple steps one after another, where the output of one step is used as input for the next step.

`parallel_chain.py`
Demonstrates how to run multiple chains at the same time using `RunnableParallel`.

`conditional_chain.py`
Shows how to use conditions to control which chain should run based on the input or output.

## Why Chains Are Needed

LLMs usually work with one input and one output, but real applications often need multiple steps. Chains help combine prompts, models, parsers, and logic into a complete workflow.

This project is for self-learning and understanding how LangChain chains work step by step.
