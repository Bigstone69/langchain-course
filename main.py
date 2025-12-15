from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama


load_dotenv()

def main():
    print("Hello from langchain-course!")
    information = """
Elon Reeve Musk [ˈiːlɒn ˈɹiːv ˈmʌsk] (* 28. Juni 1971 in Pretoria, Südafrika) ist ein südafrikanisch-kanadisch-US-amerikanischer Unternehmer und Milliardär.
 Er wurde als Gründer und technischer Leiter des PayPal-Vorgängers X.com und des Raumfahrtunternehmens SpaceX sowie als Leiter und Mitinhaber des Elektroautoherstellers 
 Tesla bekannt. Darüber hinaus gründete er weitere Unternehmen und hält seit 2022 eine Mehrheitsbeteiligung an dem Mikrobloggingdienst X (vormals Twitter).
    """
    summary_template="""
    given the information {information} about a person I want you to create:
    1.a brief summary
    2.two fun facts
    """
    summary_prompt_template = PromptTemplate(
        input_variables=[information], template=summary_template
    )
    
    llm = ChatOpenAI(temperature= 0, model="gpt-3.5")
    llm2 = ChatOllama(
            model="gpt-oss:20b",
            validate_model_on_init=True,
            temperature=0.8,)
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information":information})

if __name__ == "__main__":
    main()
