import os 
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)


class ChainState(TypedDict):
    topic: str
    explanation: str
    summary: str


def explain_topic(state: ChainState) -> ChainState:
    response = llm.invoke(
        f"Explain this topic like I am a first-year student: {state['topic']}"
    )

    return {
        **state,
        "explanation": response.content
    }


def summarize_explanation(state: ChainState) -> ChainState:
    response = llm.invoke(
        f"Summarize this explanation in 3 bullet points:\n\n{state['explanation']}"
    )

    return {
        **state,
        "summary": response.content
    }


workflow = StateGraph(ChainState)

workflow.add_node("explain_topic", explain_topic)
workflow.add_node("summarize_explanation", summarize_explanation)

workflow.set_entry_point("explain_topic")
workflow.add_edge("explain_topic", "summarize_explanation")
workflow.add_edge("summarize_explanation", END)

app = workflow.compile()


result = app.invoke({
    "topic": "TypedDict in Python",
    "explanation": "",
    "summary": ""
})

print("EXPLANATION:\n")
print(result["explanation"])

print("\nSUMMARY:\n")
print(result["summary"])
