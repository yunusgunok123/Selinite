from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client()

# Initialize a chat session
chat = client.chats.create(model="gemini-3.1-flash-lite")

# Send your message
response = chat.send_message("Hello! Confirm that you are up and running.")

print(response.text)