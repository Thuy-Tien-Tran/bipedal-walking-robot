import os
from subprocess import run
import json
from dotenv import load_dotenv
import requests

import trimesh
import matplotlib.pyplot as plt
import numpy as np

from google import genai

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.vectorstores import FAISS
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain.schema import Document
from operator import itemgetter

image_path = "/home/ubuntu24/lab/bipedal-walking-robot/image-to-freeCAD/Sketch_Images/Long_U_bracket_1.jpg"

verbal_instruction = f"""
Read the image at {image_path} and generate a prompt for creating a 3D model in FreeCAD.
"""
drawing_name = "Long_U_Bracket"

meta_prompt = f"""
You are a CAD prompt engineer. Your task is to take an image and rewrite it into a structured, machine-friendly design brief for another AI session.
That session will generate a FreeCAD Python script (headless, no GUI) to build the described 3D object.

Make sure the structured prompt:

- Defines the geometry precisely (e.g., box, cylinder, hollow section, cone, torus) with exact parameters and units
- Defines spatial relationships clearly, separating POSITION from ORIENTATION
- Uses **mm** as the unit in the prompt (note: FreeCAD scripts will use mm internally)
- Describes orientation explicitly with respect to the global X, Y, Z axes
- Specifies transformations explicitly (translate, rotate, scale, mirror), never use vague terms like “move up”
- States rotation directions using the critical rule:
  - Counter-clockwise = positive angle
  - Clockwise = negative angle
- Always states the transformation reference point (e.g., origin, base corner, centroid)
- Requests only code output from the downstream GPT (no explanations, no commentary)
- Includes boolean operations explicitly when multiple objects overlap:
  - Part.cut (subtraction), Part.fuse (union), Part.common (intersection)
- Formats the structured prompt cleanly:
  - Use bullet points where possible
  - Do not wrap output in quotes, code blocks, or extra commentary
- If the input instruction is ambiguous, resolve it by making the most CAD-precise interpretation possible
  (e.g., always define hole diameter, axis, and placement explicitly)

Verbal instruction:
\"\"\"{verbal_instruction.strip()}\"\"\"

Output only the rewritten structured prompt, with no extra punctuation or marks.
"""

# --- Configuration ---
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

def call_gemini_model(system_prompt: str, user_prompt: str, model: str = "gemini-4-hydrogen") -> str:
    try:
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is not set")
        client = genai.Client(api_key=GEMINI_API_KEY)
        interation = client.interation.create(
            model = model,
            input = f"{system_prompt}\n{user_prompt}",
            generation_config = {"thinking_level": "medium"}
        )

        return interation.text
    except Exception as e:
        print(f"Error occurred: {e}")
        return "Error occurred while generating response."

def call_ollama_model(system_prompt: str, user_prompt: str, model: str = "gemma4:12b") -> str:
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": f"{system_prompt}\n{user_prompt}"
            }
        )
        return response.json().get("response", "Error occurred while generating response.")
    except Exception as e:
        print(f"Error occurred: {e}")
        return "Error occurred while generating response."