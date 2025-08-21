# Self-RAG: Retrieval Augmented Generation with Self-Reflection

This project implements a Self-Retrieval Augmented Generation (Self-RAG) system using [LangGraph](https://github.com/langchain-ai/langgraph). It is inspired by the paper:  
**SELF-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection**  
([arXiv link](https://arxiv.org/abs/2310.01852))

## Overview

Self-RAG enhances language model responses by retrieving relevant information from a knowledge base and integrating it into generated answers. It further improves reliability by incorporating self-reflection steps, where the model critiques its own outputs for relevance, grounding, and completeness.

This implementation uses LangGraph to orchestrate the retrieval, generation, and critique steps in a modular, extensible workflow.

## Features

- **Retrieval Augmented Generation:** Retrieves relevant documents to ground model responses.
- **Self-Reflection:** Grades retrieved documents, checks for hallucinations, and validates answers.
- **Flexible Orchestration:** Built with LangGraph for easy modification and extension.
- **Supports OpenAI and HuggingFace Models:** Easily switch between different LLM providers.

## Motivation

This project is motivated by the SELF-RAG paper, which proposes a framework for improving LLM reliability by teaching models to retrieve, generate, and critique through self-reflection.

## How It Works

1. **Document Retrieval:** Fetches and splits documents from web sources.
2. **Vector Store Construction:** Embeds and stores documents for efficient similarity search.
3. **Relevance Grading:** Filters retrieved documents for relevance to the user’s question.
4. **Answer Generation:** Produces an answer grounded in the filtered documents.
5. **Hallucination Detection:** Checks if the answer is grounded in the retrieved facts.
6. **Answer Validation:** Ensures the answer addresses the original question.

All steps are orchestrated using LangGraph’s stateful workflow engine.

## Getting Started



### Installation

```bash
pip install -r requirements.txt
```

### Usage

1. Clone this repository.
2. Set up your environment variables (e.g., OpenAI or HuggingFace API keys).
3. Run the main script:

```bash
python agent_graph.py
```

You can modify the knowledge base URLs and model selection in `agent_graph.py`.

## References

- [SELF-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection (arXiv:2310.01852)](https://arxiv.org/abs/2310.01852)
- [LangGraph Documentation](https://github.com/langchain-ai/langgraph)
- [LangChain Documentation](https://python.langchain.com/)
