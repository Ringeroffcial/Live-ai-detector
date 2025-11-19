import os
from dotenv import load_dotenv
import cv2
import base64
import google.generativeai as genai

# Load environment variables
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

# Configure Gemini
genai.configure(api_key=API_KEY)
model = genai.GenerativeModel("gemini-2.5-flash")

cap = cv2.VideoCapture(0)
frame_count = 0
analysis_text = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1
    if frame_count % 30 == 0:
        _, buffer = cv2.imencode('.jpg', frame)
        encoded_image = base64.b64encode(buffer).decode('utf-8')

        prompt = """
        You are an AI vision assistant.
        1. Describe what the user is currently doing.
        2. Suggest what they should be doing if needed.
        Keep it short.
        """
        try:
            response = model.generate_content(
                [
                    prompt,
                    {"mime_type": "image/jpeg", "data": encoded_image}
                ]
            )
            analysis_text = response.text
        except Exception as e:
            analysis_text = f"AI Error: {str(e)}"

    # Display the analysis on the frame
    if analysis_text:
        cv2.putText(frame, analysis_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow("Live AI Activity Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
