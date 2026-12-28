import os

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from transformers import pipeline
import time

load_dotenv()


class Analyzer:
    def __init__(self):
        self.classifier = pipeline('zero-shot-classification', 'typeform/distilbert-base-uncased-mnli')
        self.context = [
            {
                "role": "system",
                "content": "Classify the sentiment of the text as positive, negative, or neutral.",
            },
            {
                "role": "user",
                "content": "I love this product! It's amazing.",
            },
            {
                "role": "assistant",
                "content": "Sentiment: Positive",
            },
            {
                "role": "user",
                "content": "This is the worst experience I've ever had.",
            },
            {
                "role": "assistant",
                "content": "Sentiment: Negative",
            },
            {
                "role": "user",
                "content": "It's okay, not great but not bad either.",
            },
            {
                "role": "assistant",
                "content": "Sentiment: Neutral",
            }
        ]

    def sentiment_analysis(self, text):
        # labels = ['posative', 'negative', 'neutral']
        labels = ['Electronics', 'Food', 'Sports']
        response = self.classifier(text, candidate_labels=labels)
        
        return response


def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis("this light is spesially for the cricket field")
    print(f"Sentiment: {sentiment}")

if __name__ == "__main__":
    main()
