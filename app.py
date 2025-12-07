# Improved Haiku Agent
# This version keeps looping until the LLM produces EXACT 5-7-5 syllables.
# It forces the model again and again until success.

from langgraph.graph import StateGraph
from typing import TypedDict
from langchain_groq import ChatGroq
import os
import re

os.environ.setdefault("GROQ_API_KEY", "xxxxxxxxxxxxxxxxxxxx")
llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.environ.get("GROQ_API_KEY"))

# -------------------- STATE --------------------
class AgentState(TypedDict):
    question: str
    answer: str
    topic: str

# ----------------- SYLLABLE ESTIMATOR -----------------
VOWEL_GROUP = re.compile(r"[aeiouy]+", re.IGNORECASE)
EXCEPTIONS_ADD = re.compile(r"(?:ia|io|eo|ua|eau)", re.IGNORECASE)
EXCEPTIONS_SUB = re.compile(r"(?:[^aeiouy]e$)", re.IGNORECASE)

def estimate_syllables(word: str) -> int:
    w = word.lower().strip()
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    groups = VOWEL_GROUP.findall(w)
    count = len(groups)
    if EXCEPTIONS_ADD.search(w):
        count += 1
    if EXCEPTIONS_SUB.search(w):
        count -= 1
    if w.endswith("le") and len(w) > 2 and w[-3] not in "aeiouy":
        count += 1
    return max(count, 1)

def count_syllables_line(line: str) -> int:
    words = re.findall(r"[\w'-]+", line)
    return sum(estimate_syllables(w) for w in words)

# ---------------- INPUT ANALYZER (Topic Extractor) ----------------

def input_analyser(state: AgentState) -> AgentState:
    prompt = f"Extract the main topic (max 3 words) from: '{state['question']}'. Topic only:"
    resp = llm.invoke(prompt)
    topic = resp.content.strip()
    topic = re.sub(r"[^a-zA-Z0-9\s]", "", topic)
    topic = " ".join(topic.split()[:3])
    state["topic"] = topic
    return state

# ---------------- STRICT HAIKU GENERATOR (Loops until valid) ----------------

def haiku_generator(state: AgentState) -> AgentState:
    topic = state["topic"]

    template = (
        "Write a haiku with EXACT syllables: line1=5, line2=7, line3=5.\n"
        "No titles. No explanations. Only 3 lines.\n"
        f"Topic: {topic}\n\nHaiku:"
    )

    def clean_lines(text):
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if len(lines) == 1:
            parts = re.split(r"\s*/\s*|,|;|-|\|", lines[0])
            if len(parts) >= 3:
                lines = [parts[0].strip(), parts[1].strip(), " ".join(parts[2:]).strip()]
        return lines

    while True:
        resp = llm.invoke(template)
        raw = resp.content.strip()
        lines = clean_lines(raw)

        if len(lines) != 3:
            continue

        counts = [count_syllables_line(l) for l in lines]

        if counts == [5, 7, 5]:
            state["answer"] = "\n".join(lines)
            return state
        else:
            template = (
                "Fix the haiku. Must be EXACT 5-7-5 syllables. Only 3 lines.\n"
                f"Topic: {topic}\n\nHaiku:"
            )

# ---------------- ROUTER ----------------

def router(state: AgentState) -> AgentState:
    state = input_analyser(state)
    state = haiku_generator(state)
    return state

# ---------------- GRAPH ----------------

graph = StateGraph(AgentState)

graph.add_node("router", router)
graph.add_node("input", input_analyser)
graph.add_node("haiku", haiku_generator)

graph.set_entry_point("router")
graph.set_finish_point("haiku")

app = graph.compile()

# ---------------- MAIN LOOP ----------------
if __name__ == '__main__':
    state: AgentState = {"question": "", "answer": "", "topic": ""}

    print("Strict Haiku Agent — 5/7/5 always. Type 'exit' to quit.")

    while True:
        q = input("\nEnter topic: ")
        if q.lower() == "exit":
            print("Goodbye 👋")
            break

        state["question"] = q
        state = app.invoke(state)

        print("\n--- Haiku ---\n")
        print(state["answer"])
        print("\n--------------\n")