import streamlit as st

from core.inference import MODEL_SPECS, get_model_spec, PythonMindInference


st.set_page_config(
    page_title="PythonMind",
    page_icon="🐍",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #0b1020; color: #eef2ff; }
    [data-testid="stHeader"] { background: rgba(11, 16, 32, .9); }
    [data-testid="stSidebar"] {
        background: #11182b;
        border-right: 1px solid #26324f;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid #26324f;
        border-radius: 14px;
        background: #11182b;
    }
    .block-container { max-width: 1000px; padding-top: 2rem; }
    .stButton > button { border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_engine(model_name: str) -> PythonMindInference:
    return PythonMindInference(get_model_spec(model_name), device="cpu")


with st.sidebar:
    st.title("🐍 PythonMind")
    st.caption("Your Python coding assistant")
    st.divider()

    show_experimental = st.toggle("Show experimental models", value=False)
    model_options = ["pro"]
    if show_experimental:
        model_options.extend(name for name in MODEL_SPECS if name != "pro")

    model_name = st.selectbox(
        "Model",
        options=model_options,
        format_func=lambda name: (
            "PythonMind Pro (recommended)"
            if name == "pro"
            else f"{name} · experimental"
        ),
    )

    max_new_tokens = st.slider("Maximum response length", 32, 768, 320, 32)
    temperature = st.slider(
        "Creativity",
        min_value=0.05,
        max_value=1.0,
        value=0.2,
        step=0.05,
        help="Lower values are more consistent; higher values are more varied.",
    )
    seed = st.number_input(
        "Seed",
        min_value=0,
        max_value=2147483647,
        value=42,
        step=1,
        help="Keep the same seed to make responses more repeatable.",
    )

    if st.button("＋ New conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

    st.divider()
    if model_name == "pro":
        st.caption(
            "Qwen2.5-Coder 0.5B · Apache 2.0. "
            "The first use downloads the model; later uses load it from cache."
        )
    else:
        st.caption(MODEL_SPECS[model_name].description)
    st.caption("Review and test generated code before using it.")


if "messages" not in st.session_state:
    st.session_state["messages"] = []


st.title("Python coding assistant")
st.markdown(
    "Ask for code, an explanation, or help fixing a bug. "
    "For code requests, PythonMind uses example values by default instead of "
    "asking for keyboard input."
)

if not st.session_state["messages"]:
    st.info(
        "Try: “Write a function that reverses a string and show it with "
        "the example `hello`.”"
    )

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask PythonMind...")

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("PythonMind is generating a response..."):
                engine = load_engine(model_name)
                answer = engine.generate(
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=50,
                    top_p=0.95,
                    seed=int(seed),
                )
            st.markdown(answer)
        except Exception as error:
            answer = (
                "I couldn’t generate a response. If this is the first run, "
                "check your internet connection while the model downloads. "
                f"Details: {error}"
            )
            st.error(answer)

    st.session_state["messages"].append(
        {"role": "assistant", "content": answer}
    )
