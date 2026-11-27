# AI-Powered Research Agent

## Overview

This project implements an AI-powered research agent that dynamically
selects between a Search Tool, Calculator Tool, or direct LLM response
depending on the user's question.

## Architecture

User Question
      |
      v
LLM Intent Analysis
      |
      +-------------------+
      |                   |
      v                   v
Search Tool          Calculator Tool
      |                   |
      +---------+---------+
                |
                v
       Evidence Combination
                |
                v
        Final LLM Report

## Technologies

- Python
- OpenAI API
- Tavily Search API
- Pydantic
- python-dotenv

## Features

- Dynamic tool selection
- Real web search
- Safe mathematical calculator
- LLM-based intent analysis
- Numerical validation
- Source URLs
- Error handling
- Markdown report generation

## Setup

Create a virtual environment:

python -m venv .venv

Activate on Windows:

.venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

Create `.env`:

OPENAI_API_KEY=your_key
TAVILY_API_KEY=your_key

Run:

python main.py

## Test Cases

### Test 1

Research the benefits and limitations of AI agents.

Expected:
Search Tool used.

### Test 2

Calculate the percentage increase from 200 to 250.

Expected:
Calculator Tool used.
Result = 25%.

### Test 3

Research AI market growth and calculate the increase
from 100 billion to 150 billion.

Expected:
Search + Calculator.
Calculation = 50%.

The values 100 billion and 150 billion are hypothetical.

### Test 4

What is the difference between an LLM and an AI agent?

Expected:
Direct LLM answer without unnecessary tools.

### Test 5

Calculate the percentage increase from abc to 250.

Expected:
Invalid numerical input detected.

### Test 6

Calculate the percentage increase from 0 to 100.

Expected:
Explain that standard percentage increase is undefined
because the initial value is zero.

## Security

API keys are stored in `.env`.

The `.env` file must never be committed to GitHub.

## Project Goal

The main learning objective is dynamic decision-making and
tool orchestration.