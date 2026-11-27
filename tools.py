import ast
import operator
from typing import Any

from tavily import TavilyClient
from dotenv import load_dotenv
import os


load_dotenv()


# ============================================================
# SEARCH TOOL
# ============================================================

def search_tool(search_query: str) -> dict:
    """
    Search the web using Tavily and return structured results.
    """

    if not search_query or not search_query.strip():
        return {
            "success": False,
            "query": search_query,
            "results": [],
            "error": "Search query is empty."
        }

    try:
        api_key = os.getenv("TAVILY_API_KEY")

        if not api_key:
            return {
                "success": False,
                "query": search_query,
                "results": [],
                "error": "TAVILY_API_KEY is missing."
            }

        client = TavilyClient(api_key=api_key)

        response = client.search(
            query=search_query,
            max_results=5
        )

        results = []

        for item in response.get("results", []):
            results.append({
                "title": item.get("title", ""),
                "snippet": item.get("content", ""),
                "url": item.get("url", "")
            })

        if not results:
            return {
                "success": True,
                "query": search_query,
                "results": [],
                "error": "No search results found."
            }

        return {
            "success": True,
            "query": search_query,
            "results": results
        }

    except Exception as e:

        return {
            "success": False,
            "query": search_query,
            "results": [],
            "error": str(e)
        }


# ============================================================
# SAFE CALCULATOR
# ============================================================

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:

    if isinstance(node, ast.Constant):

        if isinstance(node.value, (int, float)):
            return float(node.value)

        raise ValueError("Only numbers are allowed.")

    if isinstance(node, ast.UnaryOp):

        operation = _ALLOWED_OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Unsupported unary operator.")

        return operation(_safe_eval(node.operand))

    if isinstance(node, ast.BinOp):

        operation = _ALLOWED_OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Unsupported mathematical operator.")

        left = _safe_eval(node.left)
        right = _safe_eval(node.right)

        if isinstance(node.op, ast.Div) and right == 0:
            raise ValueError("Division by zero is not allowed.")

        return operation(left, right)

    raise ValueError("Invalid mathematical expression.")


def calculator_tool(expression: str) -> dict:
    """
    Safely calculate an arithmetic expression.
    """

    if not expression or not expression.strip():

        return {
            "success": False,
            "expression": expression,
            "result": None,
            "error": "Expression is empty."
        }

    try:

        tree = ast.parse(expression, mode="eval")

        result = _safe_eval(tree.body)

        return {
            "success": True,
            "expression": expression,
            "result": result
        }

    except Exception as e:

        return {
            "success": False,
            "expression": expression,
            "result": None,
            "error": str(e)
        }