import nest_asyncio
nest_asyncio.apply()
import asyncio

import streamlit as st
from langchain_core.messages import AIMessage
from llm import rag_pipeline



# --- Session State Init ---
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

if "interaction_history" not in st.session_state:
    st.session_state["interaction_history"] = []

if "final_response" not in st.session_state:
    st.session_state["final_response"] = ""

if "chat" not in st.session_state:
    st.session_state.chat = []


# --- Page Config ---
st.set_page_config(
    page_title="bot",
    layout="wide"
)

st.markdown(
    "<h1 style='text-align:center;'>bot</h1>",
    unsafe_allow_html=True
)


# --- Display existing chat history ---
for role, msg in st.session_state.chat:
    with st.chat_message(role):
        st.write(msg)


# --- Chat Input ---
user_msg = st.chat_input("Hi! I am your friend 😊")

if user_msg:
    # Show user message immediately
    st.session_state.chat.append(('user', user_msg))
    with st.chat_message("user"):
        st.write(user_msg)

    try:
        # --- Thinking / Processing stage ---
        with st.chat_message("assistant"):
            with st.status("🧠 thinking...", expanded=True, state="running") as status:
                st.markdown(
                    "<span style='color:#666688; font-style:italic; font-size:0.88em'>"
                    "• understanding your question and thinking..."
                    "</span>",
                    unsafe_allow_html=True
                )

                # --- Actual LLM call ---
                bot_msg_stream = asyncio.run(rag_pipeline(user_query=user_msg))

                status.update(label="✅ answer found!", state="complete", expanded=False)

            # --- Streaming output ---
            response_placeholder = st.empty()
            full_response = ""

            for chunk in bot_msg_stream:
                # chunk string ya object dono handle hoga
                if isinstance(chunk, str):
                    full_response += chunk
                elif hasattr(chunk, "content"):
                    full_response += chunk.content
                else:
                    full_response += str(chunk)

                # Har chunk ke baad update karo — streaming effect
                response_placeholder.markdown(full_response + "▌")

            # Final response — cursor hatao
            response_placeholder.markdown(full_response)

        # --- Save final_response and append to interaction_history ---
        st.session_state.final_response = full_response
        print(f"AI : {st.session_state.final_response}")

        st.session_state.interaction_history.append(
            AIMessage(content=st.session_state.final_response)
        )
    except Exception as e:
        print(f"\n\nSome error Occured :\n{e}\n\n")
        st.session_state.final_response = "Server is slow try after some time"

    # --- Save to chat history ---
    st.session_state.chat.append(('assistant', st.session_state.final_response))

    # --- Clear final_response after appending ---
    st.session_state.final_response = ""



# --- Footer ---
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center; color:gray; font-size:14px;">
        Created by <b>Priyansi,</b>  <b>Nikhil</b><br>& <b>abhishek</b><br>
        Under the Guidance of <b>Gayatri Ma'am</b>
    </div>
    """,
    unsafe_allow_html=True
)
