import dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

dotenv.load_dotenv()


def get_weather(city: str) ->dict:
    '''get the current weather for a city
    Arg: 
        city: the name of the city
    '''
    print("callled the agent")
    return {'city': city, 'weather': 'sunny, 22'}



class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.5,
        )
        self.messages = [SystemMessage("Give short answers, use the provided tools whenever needed")]
        
        self.agent = create_agent(
            model=self.llm,
            tools=[get_weather]
        )

    def chat_loop(self):
        while True:
            user_input = input("Want to say ? (enter q for quit.)").strip().lower()
            if user_input == "q":
                break

            self.messages.append(HumanMessage(user_input))

            response = self.agent.invoke({'messages': self.messages})
            self.messages.append(response['messages'][-1])
            print(response['messages'][-1].content)


def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == "__main__":
    main()
