import os

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from transformers import AutoTokenizer
import time
load_dotenv()


class ChatBot:
    total_tokens = 0
    input_tokens = 0
    output_tokens = 0
    iterations = 0
    
    def __init__(self):
        self.llm = OpenAI(api_key=os.getenv("GRAQ_API_KEY"), base_url="https://api.groq.com/openai/v1")

        self.context = [
            {
                "role": "system",
                "content": """You are Dikki, a helpful AI assistant. Introduce yourself warmly and naturally in your first response, briefly explaining how you can help the user. give all answer correct, accourate and shortly""",
            }
        ]


    def tream_contenxt(self, max_context = 5):
        if len(self.context) < max_context:
            return
        system_messages = [msg for msg in self.context if msg["role"] == "system"]
        user_messages   = [msg for msg in self.context if msg["role"] != "system"]
        
        others_messages = user_messages[-max_context:]  
        self.context = [*system_messages, *others_messages]

    def summerize_context(self, max_context = 5):
        if self.iterations % max_context != 0:
            return
        system_messages = [msg for msg in self.context if msg["role"] == "system"]
        user_messages   = [msg for msg in self.context if msg["role"] != "system"]
        early_messages, later_messages = (user_messages[0:max_context], user_messages[max_context:])

        llm_response = self.llm.chat.completions.create(
            model="openai/gpt-oss-120b", 
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant that summarizes conversations. keeping key facts and decisions."
                }, * early_messages
            ]
        )

        summerize_context = {
            "role": "system",
            "content": f"""This is the summar or the {max_context} context: {llm_response.choices[0].message.content}"""
        }
        
        self.context = [*system_messages, summerize_context, *later_messages]
        
        print("summerization is successfully done. current context is : ")

    def bot(self, message):
        self.context.append({"role": "user", "content": message})
        llm_ans = self.llm.chat.completions.create(model="openai/gpt-oss-120b", messages=self.context, stream=True)

        print('llm answer is : ', llm_ans)
        
        response_content = ""
        for chunk in llm_ans:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end="", flush=True)
                    response_content += delta
                    time.sleep(0.05) 
            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens
        
        
        self.context.append({"role": "assistant", "content": response_content})
        self.tream_contenxt()
        self.summerize_context()


    def chat(self):
        # encode_tokens = tiktoken.get_encoding('cl100k_base')
        encode_tokens = AutoTokenizer.from_pretrained("meta-models/Muse-Glimmer-1.5-30B")
        
        while True:
            self.iterations += 1
            user_input = input("Want to say ? (enter q for quit.)").strip().lower()
            if user_input == "q":
                break
            token_len = len(encode_tokens.encode(user_input))
            if  token_len > 10 :
                print(f"Your prompt to long. please enter more shorter with limit is 10. your input limit is {token_len}")
                continue
            
            if self.total_tokens > 10000:
                print("Your token is existed for today.")
                break 
        
            self.bot(user_input) 
            
    def report(self):
        for message in self.context:
            print(message)

        print('Total Token Uses is : ', self.total_tokens)
        print("Total Token Cost: ", (self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1_000_000)
        
def main():
    chatBot = ChatBot()
    chatBot.chat()
    chatBot.report()


if __name__ == "__main__":
    main()
