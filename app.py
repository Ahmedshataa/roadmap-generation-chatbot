"""Streamlit chat UI for the roadmap generator."""
import streamlit as st

from roadmap import llm
from roadmap.engine import RoadmapEngine

st.set_page_config(page_title="Roadmap Generation Chatbot", page_icon="🧭", layout="centered")


@st.cache_resource
def engine():
    return RoadmapEngine()


st.title("🧭 Roadmap Generation Chatbot")
st.caption("Tell me what you want to become, what you already know, and how many hours a week you have. "
           "Arabic or English. Example: *I want to be an LLM engineer, I know Python, 10 hours a week*.")
with st.sidebar:
    st.markdown("**How it works**")
    st.markdown("1. Your message is matched against 7 career goals and 51 topics with TF-IDF vector search.\n"
                "2. Prerequisites are added, topics you know are removed, and the rest is ordered so each "
                "prerequisite comes first.\n3. Topics are packed into weeks from your hours per week.\n"
                "4. Every resource link comes from the curated knowledge base, and all of them are free.")
    st.markdown(f"**LLM intro:** {'on' if llm.available() else 'off (set LLM_API_KEY to enable)'}")
    if st.button("New chat"):
        st.session_state.chat = []

if "chat" not in st.session_state:
    st.session_state.chat = []

for role, content in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(content)

if msg := st.chat_input("What do you want to learn?"):
    st.session_state.chat.append(("user", msg))
    with st.chat_message("user"):
        st.markdown(msg)
    rm = engine().roadmap_for(msg)
    md = rm.markdown()
    intro = None
    if llm.available():
        try:
            intro = llm.narrate(msg, md)
        except Exception as e:  # the roadmap still works without the LLM
            st.warning(f"LLM intro skipped: {e}")
    with st.chat_message("assistant"):
        if intro:
            st.markdown(intro)
        st.subheader(rm.goal_title)
        a, b, c = st.columns(3)
        a.metric("Topics", len(rm.steps))
        b.metric("Hours", rm.total_hours)
        c.metric("Weeks", rm.weeks)
        if rm.skipped:
            st.info("Skipped, you already know: " + ", ".join(rm.skipped))
        for i, s in enumerate(rm.steps, 1):
            wk = f"Week {s.week_start}" if s.week_start == s.week_end else f"Weeks {s.week_start}-{s.week_end}"
            with st.expander(f"{i}. {s.topic['title']} · {wk} · ~{s.topic['hours']} h"):
                st.write(s.topic["summary"])
                for r in s.topic["resources"]:
                    st.markdown(f"- [{r['title']}]({r['url']}) · {r['type']}")
        st.download_button("Download roadmap (.md)", md, file_name="roadmap.md")
    st.session_state.chat.append(("assistant", f"Roadmap ready: **{rm.goal_title}**, {len(rm.steps)} topics over {rm.weeks} weeks."))
