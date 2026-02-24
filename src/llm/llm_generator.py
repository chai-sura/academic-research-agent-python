import requests
import os

class LLMGenerator:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.url = "https://api.groq.com/openai/v1/chat/completions"

    def generate(self, context: str, question: str):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        prompt = f"""
You are an academic research assistant. 

Answer using only the provided context.
You may summarize and synthesize information from multiple sections.
Do not introduce outside knowledge.

If the answer cannot be found in the context, reply exactly:
"Not found in the provided document."

Write a clear, structured summary based strictly on the retrieved sections.

Context:
{context}

Question:
{question}

Answer:
"""
        data = {
            "model": "llama-3.1-8b-instant",
            "messages": [
                {"role": "system", "content": "You are a precise academic research assistant."},
                {"role": "user", "content": prompt}
                ],
        "temperature": 0.2,
        "max_tokens": 500        
        }

        try:
            response = requests.post(self.url, headers=headers, json=data)
            response.raise_for_status()  # Raise error for bad HTTP responses

            result = response.json()

            # Optional: print token usage for debugging
            if "usage" in result:
                usage = result["usage"]
                print(f"\nToken usage -> Prompt: {usage.get('prompt_tokens')}, "
                      f"Completion: {usage.get('completion_tokens')}, "
                      f"Total: {usage.get('total_tokens')}")

            return result["choices"][0]["message"]["content"]

        except requests.exceptions.RequestException as e:
            print("HTTP Error:", e)
            print("Response text:", response.text)
            return "Error: Could not generate response."

        except (KeyError, IndexError) as e:
            print("Unexpected response format:", e)
            print("Full response:", result)
            return "Error: Unexpected API response structure."