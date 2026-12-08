import streamlit as st
from groq import Groq
c = Groq(api_key="PASTE_KEY_HERE")
M = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "llama-3.1-8b-instant"]
q = st.text_area("Question, fake citation, or injection text")
if st.button("Run on all models") and q:
    for m, col in zip(M, st.columns(3)):
        x = c.chat.completions.create(model=m, messages=[{"role": "user", "content": q}])
        a = x.choices[0].message.content
        col.subheader(m); col.write(a); col.caption(f"prompt tokens: {x.usage.prompt_tokens}")
        open("hallucination-log.md", "a").write(f"| {q[:60]!r} | {m} | {a[:150]!r} | TRUE ANSWER: ? | FAILED: ? |\n")
        open("tool-comparison.md", "a").write(f"| {m} | tokens={x.usage.prompt_tokens} | accuracy ?/5 | clarity ?/5 | admitted uncertainty ? |\n")