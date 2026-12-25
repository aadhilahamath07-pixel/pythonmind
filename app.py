import streamlit as st

from core.inference import MODEL_SPECS, get_model_spec, PythonMindInference


st.set_page_config(
    page_title="PythonMind",
    page_icon="🐍",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "messages" not in st.session_state:
    st.session_state["messages"] = []


# Use Streamlit's active theme variables instead of fixed dark colours.
# This keeps the interface readable in both light and dark mode.
st.markdown(
    """
    <style>
    .stApp,
    [data-testid="stAppViewContainer"] {
        background: var(--background-color);
        color: var(--text-color);
    }

    [data-testid="stHeader"] {
        background: color-mix(in srgb, var(--background-color) 88%, transparent);
    }

    /* Keep the mobile navigation drawer fully opaque above the home page. */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div,
    [data-testid="stSidebarContent"],
    [data-testid="stSidebarUserContent"] {
        background-color: var(--secondary-background-color) !important;
        opacity: 1 !important;
        backdrop-filter: none !important;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid color-mix(in srgb, var(--text-color) 13%, transparent);
        z-index: 1000001;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.25rem;
    }

    .block-container {
        max-width: 960px;
        padding-top: 1.6rem;
        padding-bottom: 7rem;
    }

    .pm-brand {
        display: flex;
        align-items: center;
        gap: .65rem;
        margin: 0 0 .35rem;
        font-size: 1.35rem;
        font-weight: 750;
        letter-spacing: -.04em;
        color: var(--text-color);
    }

    .pm-brand-mark {
        display: inline-grid;
        place-items: center;
        width: 2.25rem;
        height: 2.25rem;
        border-radius: .8rem;
        background: var(--primary-color);
        color: white;
        font-size: 1.2rem;
    }

    .pm-hero {
        padding: 1.35rem 1.4rem;
        margin: .3rem 0 1.3rem;
        border: 1px solid color-mix(in srgb, var(--primary-color) 28%, var(--text-color) 8%);
        border-radius: 1.15rem;
        background: color-mix(in srgb, var(--primary-color) 9%, var(--secondary-background-color));
    }

    .pm-eyebrow {
        margin: 0 0 .45rem;
        color: var(--primary-color);
        font-size: .76rem;
        font-weight: 750;
        letter-spacing: .12em;
        text-transform: uppercase;
    }

    .pm-hero h1 {
        margin: 0;
        color: var(--text-color);
        font-size: clamp(1.65rem, 5vw, 2.35rem);
        line-height: 1.15;
        letter-spacing: -.045em;
    }

    .pm-hero p {
        margin: .65rem 0 0;
        max-width: 44rem;
        color: var(--text-color);
        opacity: .82;
        font-size: .98rem;
        line-height: 1.6;
    }

    [data-testid="stChatMessage"] {
        border: 1px solid color-mix(in srgb, var(--text-color) 12%, transparent);
        border-radius: 1rem;
        background: var(--secondary-background-color);
        padding: .9rem 1rem;
        margin-bottom: .8rem;
    }

    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] label {
        color: var(--text-color);
    }

    [data-testid="stChatInput"] {
        border-color: color-mix(in srgb, var(--primary-color) 45%, var(--text-color) 12%);
        border-radius: 1rem;
    }

    [data-testid="stChatInput"] textarea {
        color: var(--text-color);
    }

    .stButton > button {
        min-height: 2.8rem;
        border-radius: .85rem;
        font-weight: 600;
        transition: border-color .18s ease, transform .18s ease;
    }

    .stButton > button:hover {
        border-color: var(--primary-color);
        transform: translateY(-1px);
    }

    [data-testid="stCode"] {
        border: 1px solid color-mix(in srgb, var(--text-color) 12%, transparent);
        border-radius: .8rem;
    }

    [data-testid="stAlert"] {
        border-radius: .9rem;
    }

    @media (max-width: 640px) {
        .block-container {
            padding: 1rem .85rem 6rem;
        }

        .pm-hero {
            padding: 1.1rem;
            border-radius: 1rem;
        }

        [data-testid="stChatMessage"] {
            padding: .75rem;
        }

        [data-testid="stSidebar"] {
            border-right: 0;
        }
    }

    @media (prefers-reduced-motion: reduce) {
        .stButton > button {
            transition: none;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_engine(model_name: str) -> PythonMindInference:
    return PythonMindInference(get_model_spec(model_name), device="cpu")


with st.sidebar:
    st.markdown(
        '<div class="pm-brand"><span class="pm-brand-mark">🐍</span>PythonMind</div>',
        unsafe_allow_html=True,
    )
    st.caption("Your personal Python coding assistant")
    st.divider()

    if st.button("＋  New conversation", use_container_width=True, type="primary"):
        st.session_state["messages"] = []
        st.rerun()

    st.markdown("#### Assistant settings")
    show_experimental = st.toggle("Show experimental models", value=False)
    model_options = ["pro"]
    if show_experimental:
        model_options.extend(name for name in MODEL_SPECS if name != "pro")

    model_name = st.selectbox(
        "AI model",
        options=model_options,
        format_func=lambda name: (
            "PythonMind Pro · Recommended"
            if name == "pro"
            else f"{name} · Experimental"
        ),
    )

    with st.expander("Response controls", expanded=False):
        max_new_tokens = st.slider("Response length", 32, 768, 320, 32)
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

    st.divider()
    if model_name == "pro":
        st.caption(
            "Qwen2.5-Coder 0.5B · Apache 2.0. "
            "The first use downloads the model; later uses load it from cache."
        )
    else:
        st.caption(MODEL_SPECS[model_name].description)
    st.caption("Tip: Always review and test generated code before using it.")


st.markdown(
    """
    <section class="pm-hero">
        <div class="pm-eyebrow">Your coding companion</div>
        <h1>Build something great with Python.</h1>
        <p>Ask a question, explore an idea, understand a concept, or get help
        debugging. PythonMind is ready to work through it with you.</p>
    </section>
    """,
    unsafe_allow_html=True,
)


if not st.session_state["messages"]:
    st.markdown("##### Start with an idea")
    st.caption("Choose a prompt below or type your own question.")

    quick_prompts = [
        ("🐍  Write Python code", "Write a Python function that reverses a string. Explain it with an example."),
        ("📘  Explain a concept", "Explain Python lists and tuples with simple examples."),
        ("🛠️  Fix a bug", "Show me a common Python error and explain how to debug and fix it."),
    ]
    prompt_columns = st.columns(3)
    for column, (label, prompt_text) in zip(prompt_columns, quick_prompts):
        with column:
            if st.button(label, use_container_width=True):
                st.session_state["pending_prompt"] = prompt_text
                st.rerun()


for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


suggested_prompt = st.session_state.pop("pending_prompt", None)
chat_prompt = st.chat_input("Message PythonMind...")
prompt = suggested_prompt or chat_prompt


if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("PythonMind is thinking..."):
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
