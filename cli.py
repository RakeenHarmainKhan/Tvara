from google import genai
import os
os.environ["GOOGLE_API_KEY"] = "AIzaSyDR1jjOrwTG1ZHUnXZUmA2cm0PwjmgvuZg"
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

response = client.models.generate_content(
    model="gemini-3-flash-preview",
    contents="Explain how AI works in a few words",
)

# prompt = "Explain how AI works in a few words"
# response = client.models.generate_content(prompt=prompt, model="gemini-3-flash-preview")

print(response.text)