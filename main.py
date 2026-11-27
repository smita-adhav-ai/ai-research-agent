import json
import os
import re
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from tools import search_tool, calculator_tool


# ============================================================
# LOAD ENVIRONMENT
# ============================================================

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")


if not OPENAI_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY is missing. Add it to your .env file."
    )


client = OpenAI(api_key=OPENAI_API_KEY)


# ============================================================
# PYDANTIC SCHEMA
# ============================================================

class AgentDecision(BaseModel):

    research_topic: str = Field(
        description="Main topic of the user's question."
    )

    needs_search: bool = Field(
        description="Whether external web research is required."
    )

    needs_calculation: bool = Field(
        description="Whether a mathematical calculation is required."
    )

    search_query: Optional[str] = Field(
        default=None,
        description="Search query if web research is required."
    )

    calculation_type: Optional[str] = Field(
        default=None,
        description="Type of calculation."
    )

    initial_value: Optional[float] = None

    final_value: Optional[float] = None

    calculation_expression: Optional[str] = None


# ============================================================
# LLM CALL
# ============================================================

def call_llm(prompt: str) -> str:

    response = client.responses.create(
        model=OPENAI_MODEL,
        input=prompt
    )

    return response.output_text


# ============================================================
# STEP 1: ANALYZE QUESTION
# ============================================================

def analyze_question(question: str) -> AgentDecision:

    prompt = f"""
You are the decision-making brain of an AI Research Agent.

Analyze the user's question.

You must decide:

1. What is the main research topic?
2. Is web search required?
3. Is mathematical calculation required?
4. If search is required, create a useful search query.
5. If calculation is required, identify the calculation.
6. Extract numerical values ONLY if they are explicitly present
   or clearly supported by the question.
7. Never invent numerical values.

Important rules:

- Current/latest/research/facts requiring evidence -> search.
- Mathematical calculations -> calculator.
- Simple conceptual questions can be answered directly.
- Do not search just because the word "AI" appears.
- Do not calculate unless a real calculation is requested.

User question:

{question}

Return ONLY valid JSON in this format:

{{
    "research_topic": "...",
    "needs_search": true,
    "needs_calculation": false,
    "search_query": "...",
    "calculation_type": null,
    "initial_value": null,
    "final_value": null,
    "calculation_expression": null
}}
"""

    try:

        raw_response = call_llm(prompt)

        # Extract JSON from model response
        match = re.search(
            r"\{.*\}",
            raw_response,
            re.DOTALL
        )

        if not match:
            raise ValueError(
                "LLM did not return valid JSON."
            )

        json_text = match.group(0)

        data = json.loads(json_text)

        decision = AgentDecision.model_validate(data)

        return decision

    except (
        json.JSONDecodeError,
        ValidationError,
        ValueError
    ) as e:

        print(f"Intent analysis error: {e}")

        # Safe fallback
        return AgentDecision(
            research_topic=question,
            needs_search=False,
            needs_calculation=False
        )


# ============================================================
# CALCULATION VALIDATION
# ============================================================

def build_percentage_expression(
    initial_value: Optional[float],
    final_value: Optional[float]
) -> Optional[str]:

    if initial_value is None or final_value is None:
        return None

    if initial_value == 0:
        return None

    return (
        f"(({final_value} - {initial_value}) "
        f"/ {initial_value}) * 100"
    )


# ============================================================
# EXTRACT CALCULATION FROM QUESTION
# ============================================================

def extract_percentage_values(
    question: str
):

    # Examples:
    # from 200 to 250
    # from $200 to $250
    # from 100 billion to 150 billion

    pattern = r"""
        from\s+
        (?:\$)?\s*
        ([0-9]+(?:\.[0-9]+)?)
        (?:\s*[a-zA-Z]+)?
        \s+to\s+
        (?:\$)?\s*
        ([0-9]+(?:\.[0-9]+)?)
    """

    match = re.search(
        pattern,
        question,
        re.IGNORECASE | re.VERBOSE
    )

    if not match:
        return None, None

    try:

        initial_value = float(match.group(1))
        final_value = float(match.group(2))

        return initial_value, final_value

    except ValueError:

        return None, None


# ============================================================
# STEP 2: EXECUTE SEARCH
# ============================================================

def execute_search(decision: AgentDecision) -> dict:

    if not decision.needs_search:

        return {
            "success": True,
            "results": []
        }

    query = decision.search_query

    if not query:
        query = decision.research_topic

    print("\n[TOOL] Search Tool")
    print(f"Query: {query}")

    result = search_tool(query)

    if result["success"]:

        print(
            f"Search completed. "
            f"{len(result['results'])} results found."
        )

    else:

        print(
            f"Search failed: {result.get('error')}"
        )

    return result


# ============================================================
# STEP 3: EXECUTE CALCULATION
# ============================================================

def execute_calculation(
    decision: AgentDecision,
    question: str
) -> dict:

    if not decision.needs_calculation:

        return {
            "success": True,
            "result": None,
            "skipped": True
        }

    initial = decision.initial_value
    final = decision.final_value

    # If LLM didn't extract values,
    # try extracting them safely from the question.
    if initial is None or final is None:

        initial, final = extract_percentage_values(question)

    if initial is None or final is None:

        return {
            "success": False,
            "result": None,
            "error": (
                "Could not identify valid numerical "
                "values for the calculation."
            )
        }

    # Special case: denominator = zero
    if initial == 0:

        return {
            "success": False,
            "result": None,
            "error": (
                "Standard percentage increase is undefined "
                "when the initial value is zero."
            )
        }

    expression = decision.calculation_expression

    if not expression:

        expression = build_percentage_expression(
            initial,
            final
        )

    if not expression:

        return {
            "success": False,
            "result": None,
            "error": "Could not build calculation expression."
        }

    print("\n[TOOL] Calculator Tool")
    print(f"Expression: {expression}")

    result = calculator_tool(expression)

    if result["success"]:

        print(
            f"Calculator result: "
            f"{result['result']}%"
        )

    else:

        print(
            f"Calculation failed: "
            f"{result.get('error')}"
        )

    return result


# ============================================================
# FORMAT SEARCH EVIDENCE
# ============================================================

def format_search_results(search_results: dict) -> str:

    if not search_results.get("success"):
        return (
            "Search failed. Do not pretend that search "
            "evidence was successfully retrieved."
        )

    results = search_results.get("results", [])

    if not results:
        return "No search results were found."

    evidence = []

    for index, result in enumerate(results, start=1):

        evidence.append(
            f"""
SOURCE {index}

Title:
{result.get('title')}

Snippet:
{result.get('snippet')}

URL:
{result.get('url')}
"""
        )

    return "\n".join(evidence)


# ============================================================
# STEP 4: GENERATE FINAL REPORT
# ============================================================

def generate_final_report(
    question: str,
    decision: AgentDecision,
    search_results: dict,
    calculation_result: dict
) -> str:

    search_evidence = format_search_results(
        search_results
    )

    calculation_text = json.dumps(
        calculation_result,
        indent=2
    )

    prompt = f"""
You are the final reporting component of an AI Research Agent.

Create a reliable research report based ONLY on:

1. User question
2. Agent decision
3. Search evidence
4. Calculator output

Do NOT invent facts, values, sources, or URLs.

If search failed, clearly say so.

If calculation failed, clearly explain why.

If the user supplied hypothetical values,
label them as hypothetical.

Do not present hypothetical values as real-world statistics.

The report should contain:

RESEARCH QUESTION

EXECUTIVE SUMMARY

KEY FINDINGS

NUMERICAL DATA
Only when applicable.

CALCULATION AND FORMULA
Only when applicable.

CALCULATED RESULT
Only when applicable.

CONCLUSION

SOURCES AND URLS
Only use URLs returned by the Search Tool.

LIMITATIONS OR ASSUMPTIONS

--------------------------------

USER QUESTION:

{question}

--------------------------------

AGENT DECISION:

{decision.model_dump_json(indent=2)}

--------------------------------

SEARCH EVIDENCE:

{search_evidence}

--------------------------------

CALCULATOR OUTPUT:

{calculation_text}
"""

    print("\n[LLM] Generating final research report...")

    return call_llm(prompt)


# ============================================================
# SAVE REPORT
# ============================================================

def save_report(
    question: str,
    report: str
):

    os.makedirs(
        "outputs/reports",
        exist_ok=True
    )

    safe_name = re.sub(
        r"[^a-zA-Z0-9]+",
        "_",
        question
    )[:60]

    file_path = (
        f"outputs/reports/{safe_name}.md"
    )

    with open(
        file_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    return file_path


# ============================================================
# MAIN AGENT WORKFLOW
# ============================================================

def run_agent(question: str):

    print("\n========================================")
    print("        AI RESEARCH AGENT")
    print("========================================")

    print("\nUser Question:")
    print(question)

    # --------------------------------------------------------
    # STEP 1
    # --------------------------------------------------------

    print("\n[1] Analyzing user question...")

    decision = analyze_question(question)

    print(
        f"[2] Search required: "
        f"{decision.needs_search}"
    )

    print(
        f"[3] Calculation required: "
        f"{decision.needs_calculation}"
    )

    print(
        f"[4] Research topic: "
        f"{decision.research_topic}"
    )

    # --------------------------------------------------------
    # STEP 2
    # --------------------------------------------------------

    search_results = execute_search(
        decision
    )

    # --------------------------------------------------------
    # STEP 3
    # --------------------------------------------------------

    calculation_result = execute_calculation(
        decision,
        question
    )

    # --------------------------------------------------------
    # STEP 4
    # --------------------------------------------------------

    report = generate_final_report(
        question,
        decision,
        search_results,
        calculation_result
    )

    # --------------------------------------------------------
    # STEP 5
    # --------------------------------------------------------

    print("\n========================================")
    print("           FINAL REPORT")
    print("========================================\n")

    print(report)

    # Save report
    file_path = save_report(
        question,
        report
    )

    print("\n========================================")
    print(f"Report saved to: {file_path}")
    print("========================================")


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    question = input(
        "\nEnter your research question: "
    ).strip()

    if not question:

        print("Question cannot be empty.")

    else:

        run_agent(question)