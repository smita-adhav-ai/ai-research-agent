import os
from dotenv import load_dotenv
from openai import OpenAI
from tavily import TavilyClient

# Load API keys from .env
load_dotenv()

openai_key = os.getenv("OPENAI_API_KEY")
tavily_key = os.getenv("TAVILY_API_KEY")


# Test 1: OpenAI API
def test_openai():
    print("\nTesting OpenAI API...")

    if not openai_key:
        print("OpenAI API key is missing.")
        return

    try:
        client = OpenAI(api_key=openai_key)

        response = client.responses.create(
            model="gpt-4.1-mini",
            input="Reply with only: OpenAI connection successful."
        )

        print("OpenAI response:", response.output_text)

    except Exception as error:
        print("OpenAI error:", error)


# Test 2: Tavily API
def test_tavily():
    print("\nTesting Tavily API...")

    if not tavily_key:
        print("Tavily API key is missing.")
        return

    try:
        client = TavilyClient(api_key=tavily_key)

        response = client.search(
            query="What is artificial intelligence?",
            max_results=2
        )

        print("Tavily search successful!")

        for result in response.get("results", []):
            print("Title:", result.get("title"))
            print("URL:", result.get("url"))

    except Exception as error:
        print("Tavily error:", error)


if __name__ == "__main__":
    test_openai()
    test_tavily()