import streamlit as st
from llama_cpp import Llama
from datetime import datetime

# Initialize the Starling-LM-7B-alpha-GGUF language model
llm = Llama(
    model_path="starling-lm-7b-alpha.Q4_K_M.gguf",
    n_ctx=8192,
    n_threads=2
)

# Predefined responses for common queries
common_queries = {
    "What are your business hours?": "Our business hours are Monday to Friday, 9:00 AM to 5:00 PM.",
    "Do you offer refunds?": "Yes, we offer refunds within 30 days of purchase. Please refer to our refund policy for more details.",
    "Can I change my order?": "Yes, you can change your order before it has been shipped. Please contact our customer support for assistance.",
    "How can I contact support?": "You can contact our support team via email at support@help.com or by phone at 1-800-123-4567."
}

# Function to get chatbot response
def get_chatbot_response(user_input, chat_history):
    if user_input in common_queries:
        return common_queries[user_input]
    
    prompt = "\n".join(chat_history + [f"GPT4 User: {user_input}GPT4 Assistant:"])
    generated_text = llm(prompt, max_tokens=512, stop=["</s>"], echo=False, stream=True)

    response = ""
    for chunk in generated_text:
        response += chunk["choices"][0]["text"]

    return response

# Main function for the chatbot app
def main():
    st.title("Customer Support Chatbot")
    st.write("Welcome to our customer support chatbot. How can I assist you today? You can ask me questions about our products, services, or policies.")
    # Example usages
    st.write("Example usages:")
    
    st.info("What experiment did the cosmonauts install on Nauka during Expedition 70 on the ISS Poisk module?")
    st.info("What issue did the cosmonauts face during the radar deployment on the ISS, and how do they plan to address it?")
    st.info("What were the main tasks accomplished during the ninth spacewalk of Expedition 69 on the ISS Poisk module?")
    st.info("How many launches are planned for 2024 in the different orbital regimes according to the information provided?")

    # User authentication
  
    st.success(f"Welcome,  How can I help you today?")

    # Load chat history
    chat_history = st.session_state.get('chat_history', [])

    # Chat input
    user_input = st.text_area(f"Type your message as ", key=f"input", height=100)

    # Send button
    if st.button("Send"):
        if not user_input.strip():
            st.warning("Please enter a message.")
        else:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            chat_history.append(f"**** ({timestamp}): {user_input}")
            response = get_chatbot_response(user_input, chat_history)
            chat_history.append(f"**Chatbot** ({timestamp}): {response}")
            st.session_state.chat_history = chat_history

    # Display chat history
    for message in chat_history:
        st.markdown(message, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
