from dotenv import load_dotenv
import os
import streamlit as st
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()
hf_token = os.getenv("HF_TOKEN")

llm = ChatHuggingFace(
    llm=HuggingFaceEndpoint(
        repo_id="openai/gpt-oss-20b",
        huggingfacehub_api_token=hf_token,
        temperature=0.7,
        max_new_tokens=3000
    )
)

def build_prompt(skill_level, goal, time_commitment, preferences):
    return f"""
You are an expert mentor.

Create a structured 8-week personalized learning roadmap.

User:
- Skill Level: {skill_level}
- Goal: {goal}
- Time/day: {time_commitment} hours
- Style: {preferences}

Include:
- Weekly breakdown
- Topics
- Tasks
- Mini projects
- Resources

Format nicely with headings.
"""

def generate_learning_path(prompt):
    response = llm.invoke(prompt)
    return response.content

# UI
st.set_page_config(page_title="AI Learning Path Generator")
st.title("🧠 Personalized Learning Path Generator")

skill_level = st.selectbox("Skill Level", ["Beginner", "Intermediate", "Advanced"])
goal = st.text_input("Your Goal")
time_commitment = st.slider("Hours/day", 1, 10, 2)
preferences = st.selectbox("Learning Style", ["Videos", "Articles", "Projects"])

if st.button("Generate 🚀"):
    with st.spinner("Generating..."):
        prompt = build_prompt(skill_level, goal, time_commitment, preferences)
        output = generate_learning_path(prompt)

    st.markdown("## 📍 Your Roadmap")
    st.markdown(output)