import os

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from transformers import AutoTokenizer
import time

load_dotenv()


class Analyzer:
    def __init__(self):
        self.llm = OpenAI(api_key=os.getenv("GRAQ_API_KEY"), base_url="https://api.groq.com/openai/v1")
        self.context = [
            {
                "role": "system",
                "content": "Classify the sentiment of the text as positive, negative, or neutral.",
            }
        ]

    def sentiment_analysis(self, text):
        llm_response = self.llm.chat.completions.create(
            model="openai/gpt-oss-120b",
            temperature=0.1,
            messages=[
                *self.context,
                {"role": "user", "content": text},
            ],
        )
        
        return llm_response.choices[0].message.content


def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis("it's awesome")
    print(f"Sentiment: {sentiment}")

if __name__ == "__main__":
    main()
