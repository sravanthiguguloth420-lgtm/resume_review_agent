import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_mistralai import ChatMistralAI
from pypdf import PdfReader

load_dotenv()

# -----------------------------
# LLM
# -----------------------------
llm = ChatMistralAI(
    api_key=os.getenv("MISTRAL_API_KEY"),
    model="mistral-small-latest",
    temperature=0
)

# -----------------------------
# Resume Parser Tool
# -----------------------------
@tool
def read_resume(file_path: str) -> str:
    """Read text from a PDF resume."""
    try:
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        return str(e)

# -----------------------------
# ATS Score Tool
# -----------------------------
@tool
def ats_score(resume: str) -> str:
    """Estimate a simple ATS score."""
    score = 70

    keywords = [
        "python", "java", "sql", "aws",
        "docker", "git", "machine learning",
        "fastapi", "gradio"
    ]

    for word in keywords:
        if word.lower() in resume.lower():
            score += 3

    return f"Estimated ATS Score: {min(score,100)}/100"

# -----------------------------
# Resume Review Tool
# -----------------------------
@tool
def review_resume(resume: str) -> str:
    """Review a resume and provide suggestions."""
    prompt = f"""
You are an expert Resume Reviewer.

Analyze this resume and provide:

1. Resume Score (/10)
2. ATS Score
3. Strengths
4. Weaknesses
5. Missing Skills
6. Grammar Suggestions
7. Improvement Tips
8. Final Verdict

Resume:

{resume}
"""

    response = llm.invoke(prompt)
    return response.content

# -----------------------------
# Agent
# -----------------------------
agent = create_agent(
    model=llm,
    tools=[
        read_resume,
        ats_score,
        review_resume
    ],
    system_prompt="""
You are an AI Resume Review Agent.

Always:
1. Read the uploaded resume.
2. Extract text.
3. Analyze the resume.
4. Estimate ATS score.
5. Find strengths.
6. Find weaknesses.
7. Suggest improvements.
8. Give a final review.
"""
)

# -----------------------------
# Chat Loop
# -----------------------------
print("=" * 50)
print("AI Resume Review Agent")
print("=" * 50)

while True:
    path = input("\nEnter Resume PDF Path (or 'exit'): ")

    if path.lower() == "exit":
        break

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": f"Review this resume: {path}"
                }
            ]
        }
    )

    print("\nResume Review:\n")
    print(result["messages"][-1].content)