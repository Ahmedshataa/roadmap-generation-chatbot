# Roadmap Generation Chatbot

A chatbot that turns "what I want to become" into a week-by-week learning roadmap with free resources. Write in Arabic or English.

> *I want to be an LLM engineer, I know Python and git, 10 hours a week*
> → **LLM / GenAI Engineer**: 21 topics in order, packed into 18 weeks, each with links to free courses and docs.


## Screenshots

| A roadmap in English | ...and in Arabic |
|---|---|
| ![English roadmap](docs/screenshots/roadmap-2-plan.jpg) | ![Arabic request](docs/screenshots/roadmap-3-arabic.jpg) |

## How it works

1. **Parse** the message: the goal, hours per week (`10 hours a week`, `ساعتين في اليوم`), and what you already know (`I know Python`, `بعرف بايثون`).
2. **Retrieve** with vector search: the message is embedded with TF-IDF and matched by cosine similarity against 7 career goals and 51 curated topics (`data/topics.json`).
3. **Plan**: add every prerequisite, drop what you know (and its prerequisites), order topics so each prerequisite comes first, then pack them into weeks by your hours.
4. **Optional LLM intro** with LangChain: set `LLM_API_KEY` (any OpenAI-compatible endpoint, e.g. a free Groq key with `LLM_BASE_URL`) and the model writes a short personal intro. It only sees the retrieved roadmap, so it cannot invent topics or links. Without a key everything else still works.

Every resource in the knowledge base is free: official docs, Kaggle Learn, Hugging Face courses, fast.ai, 3Blue1Brown, Khan Academy and similar.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tests

```bash
pytest -q
```

## Layout

```
data/build_topics.py   the knowledge base source (topics, prerequisites, resources, goals)
data/topics.json       generated from it
roadmap/engine.py      parsing, TF-IDF retrieval, prerequisite planning, weekly schedule
roadmap/llm.py         optional LangChain intro
app.py                 Streamlit chat
```
