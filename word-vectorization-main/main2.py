import streamlit as st
from streamlit_chat import message
from dotenv import load_dotenv
from langchain.chat_models import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage, AIMessage

def initialize_env():
    """Load environment variables."""
    load_dotenv()
    openai_api_key = st.secrets["OPENAI_API_KEY"]
    return openai_api_key

def handle_userinput(user_question, api_key):
    """Process the user's question using the language model."""
    try:
        llm = ChatOpenAI(openai_api_key=api_key, model_name="gpt-3.5-turbo")
        response = llm.invoke(str(user_question))  # Assuming 'ask' is the method to get a response
        update_messages(user_question, response)
    except Exception as e:
        st.error("Failed to process your question. Please try again later.")
        st.error(f"Error: {str(e)}")

def update_messages(user_question, response):
    """Update the session state with new messages and display them."""
    st.session_state.messages.append(HumanMessage(content=user_question))
    st.session_state.messages.append(AIMessage(content=response))
    display_messages()

def display_messages():
    """Display chat messages in Streamlit."""
    hist = st.session_state.get('messages', [])
    for i, msg in enumerate(hist):
        if isinstance(msg, HumanMessage):
            message(msg.content, is_user=True, key=f"{i}_user")
        else:
            message(msg.content, is_user=False, key=f"{i}_ai")


def main():
    """Main function to run the Streamlit app."""
    st.set_page_config(page_title="Chatbot - Virtual Assistant", page_icon=":books:")
    api_key = initialize_env()

    if "messages" not in st.session_state:
        st.session_state.messages = [SystemMessage(content="Hi, How can i help you.")]

    st.header("Chatbot - Virtual Assistant")
    st.write('sample questions')
    st.info("What experiment did the cosmonauts install on Nauka during Expedition 70 on the ISS Poisk module?")
    st.info("What issue did the cosmonauts face during the radar deployment on the ISS, and how do they plan to address it?")
    st.info("What were the main tasks accomplished during the ninth spacewalk of Expedition 69 on the ISS Poisk module?")
    st.info("How many launches are planned for 2024 in the different orbital regimes according to the information provided?")

    user_question = st.text_input("Chat with us to find out more about our Organization:")

    if user_question:
        handle_userinput(user_question, api_key)

if __name__ == '__main__':
    main()
