import os

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class ChatBot:
    total_tokens = 0
    input_tokens = 0
    output_tokens = 0
    
    def __init__(self):
        self.llm = OpenAI(api_key=os.getenv("GRAQ_API_KEY"), base_url="https://api.groq.com/openai/v1")

        self.context = [
            {
                "role": "system",
                "content": """You are Dikki, a helpful AI assistant. Introduce yourself warmly and naturally in your first response, briefly explaining how you can help the user. give all answer correct, accourate and shortly""",
            }
        ]

    def bot(self, message):
        self.context.append({"role": "user", "content": message})
        llm_ans = self.llm.chat.completions.create(model="openai/gpt-oss-120b", messages=self.context)

        llm_response = llm_ans.choices[0].message
        
        self.context.append({"role": llm_response.role, "content": llm_response.content})
        
        self.total_tokens += llm_ans.usage.total_tokens
        self.input_tokens += llm_ans.usage.prompt_tokens
        self.output_tokens += llm_ans.usage.completion_tokens
        
        return llm_response.content


    def chat(self):
        encode_tokens = tiktoken.get_encoding('cl100k_base')
        
        while True:
            user_input = input("Want to say ? (enter q for quit.)").strip().lower()
            if user_input == "q":
                break
            token_len = len(encode_tokens.encode(user_input))
            if  token_len > 10 :
                print(f"Your prompt to long. please enter more shorter with limit is 10. your input limit is {token_len}")
                continue
            
            
            chat_ans = self.bot(user_input)
            print(chat_ans)
            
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
