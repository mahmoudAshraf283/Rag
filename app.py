from flask import Flask, request, jsonify, render_template
import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline
from openai import OpenAI
import smtplib
from email.mime.text import MIMEText
from datetime import datetime
import re
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# --- Load chunks and embeddings ---
if not os.path.exists('chunks.txt'):
    raise FileNotFoundError("chunks.txt not found in the current directory.")
if not os.path.exists('embeddings.npy'):
    raise FileNotFoundError("embeddings.npy not found in the current directory.")

with open('chunks.txt', 'r', encoding='utf-8') as f:
    all_chunks = [line.strip() for line in f if line.strip()]

embeddings = np.load('embeddings.npy')

try:
    model = SentenceTransformer('all-MiniLM-L6-v2')
except Exception as e:
    raise RuntimeError(f"Failed to load SentenceTransformer model: {e}")

# --- Local summarizer ---
summarizer = pipeline("summarization", model="t5-small")

# --- OpenAI setup ---
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY environment variable not set")
client = OpenAI(api_key=OPENAI_API_KEY)
SCORE_THRESHOLD = 0.2  # Threshold for using OpenAI if score is low

# --- Email setup ---
SMTP_SERVER = os.getenv('SMTP_SERVER', 'smtp.gmail.com')
SMTP_PORT = int(os.getenv('SMTP_PORT', '587'))
EMAIL_USER = os.getenv('EMAIL_USER')
EMAIL_PASS = os.getenv('EMAIL_PASS')
if not EMAIL_USER or not EMAIL_PASS:
    print("Warning: EMAIL_USER or EMAIL_PASS not set. Email reminders will not work.")

# --- Library data ---
BOOKS_PATH = 'data/books.json'
BORROWED_PATH = 'borrowed.json'

with open(BOOKS_PATH, 'r') as f:
    books = json.load(f)

if not os.path.exists(BORROWED_PATH):
    with open(BORROWED_PATH, 'w') as f:
        json.dump([], f)

with open(BORROWED_PATH, 'r') as f:
    borrowed = json.load(f)

def save_borrowed():
    with open(BORROWED_PATH, 'w') as f:
        json.dump(borrowed, f)

def is_list_query(question):
    question_lower = question.lower()
    patterns = [
        r'\b(list|show|give|all|what are)\b.*\bbooks\b',
        r'\bbooks\s*(in|of|by|from)\s*category\b',
        r'\bbooks\s*(in|of|by|from)\s*\w+\b'
    ]
    return any(re.search(pattern, question_lower) for pattern in patterns)

def get_list_answer(question):
    question_lower = question.lower()
    category_match = re.search(r'\bbooks\s*(in|of|by|from)\s*(\w+)\b', question_lower)
    if category_match:
        category = category_match.group(2).capitalize()
        matching_books = [book['name'] for book in books if book['category'].lower() == category.lower()]
        if matching_books:
            return f"Books in {category} category: {', '.join(matching_books)}", 1.0, "Library"
        return f"No books found in {category} category.", 1.0, "Library"
    all_books = [book['name'] for book in books]
    return f"All books in the library: {', '.join(all_books)}", 1.0, "Library"

def generate_answer(question, top_n=4, summarize=True):
    query_embedding = model.encode([question])
    similarities = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = similarities.argsort()[-top_n:][::-1]
    top_scores = [similarities[i] for i in top_indices]
    context = " ".join([all_chunks[i] for i in top_indices])
    max_score = float(max(top_scores))

    if max_score < SCORE_THRESHOLD:
        try:
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant. Provide a concise and accurate answer to the question."},
                    {"role": "user", "content": question}
                ],
                max_tokens=150,
                temperature=0.5
            )
            answer = response.choices[0].message.content.strip()
            return answer, max_score, "OpenAI"
        except Exception as e:
            return f"OpenAI error: {str(e)}", max_score, "OpenAI"

    if summarize:
        try:
            max_length = 80 if question.startswith("Summarize: ") else 120
            summary = summarizer(context, max_length=max_length, min_length=30, do_sample=False)
            return summary[0]['summary_text'], max_score, "RAG"
        except Exception:
            return context, max_score, "RAG"
    else:
        return context, max_score, "RAG"

def generate_reminder_message(user_email):
    user_borrowed = [b for b in borrowed if b['user_email'] == user_email]
    if not user_borrowed:
        return "No borrowed books found."

    try:
        prompt = f"Create a simple reminder for user {user_email} about their borrowed books: {json.dumps(user_borrowed)}"
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an AI reminder agent. Generate a polite email reminder about book return dates."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=200,
            temperature=0.5
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error generating reminder: {str(e)}"

def send_email(to_email, subject, body):
    if not EMAIL_USER or not EMAIL_PASS:
        return "Email configuration not set."

    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = EMAIL_USER
    msg['To'] = to_email

    try:
        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.starttls()
            server.login(EMAIL_USER, EMAIL_PASS)
            server.send_message(msg)
        return "Email sent successfully."
    except Exception as e:
        return f"Error sending email: {str(e)}"

# --- Flask App ---
app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def home():
    return render_template('rag_qa.html')

@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json()
    if not data:
        return jsonify(error="Invalid or missing JSON"), 400
    question = data.get('question', '')
    if not question:
        return jsonify(error="No question provided"), 400
    try:
        summarize = question.startswith("Summarize: ")
        answer, score, source = generate_answer(question, summarize=summarize)
        return jsonify(answer=answer, score=round(score, 3), source=source), 200
    except Exception as e:
        return jsonify(error=str(e)), 500

@app.route('/borrow', methods=['POST'])
def borrow():
    data = request.get_json()
    user_email = data.get('user_email')
    book_name = data.get('book_name')
    return_date_str = data.get('return_date')  

    if not user_email or not book_name or not return_date_str:
        return jsonify(error="Missing parameters"), 400

    if not any(b['name'] == book_name for b in books):
        return jsonify(error="Book not found"), 404

    borrowed.append({
        "user_email": user_email,
        "book_name": book_name,
        "return_date": return_date_str
    })
    save_borrowed()

    # --- Send email confirmation when borrowing ---
    subject = "Library Borrow Confirmation"
    body = f"Hello,\n\nYou have successfully borrowed '{book_name}'. Please return it by {return_date_str}.\n\nThank you!"
    send_result = send_email(user_email, subject, body)

    return jsonify(message="Book borrowed successfully", email_status=send_result), 200

@app.route('/return_book', methods=['POST'])
def return_book():
    data = request.get_json()
    user_email = data.get('user_email')
    book_name = data.get('book_name')

    if not user_email or not book_name:
        return jsonify(error="Missing parameters"), 400

    global borrowed
    borrowed = [b for b in borrowed if not (b['user_email'] == user_email and b['book_name'] == book_name)]
    save_borrowed()
    return jsonify(message="Book returned successfully"), 200

@app.route('/remind', methods=['POST'])
def remind():
    data = request.get_json()
    user_email = data.get('user_email')

    if not user_email:
        return jsonify(error="Missing user_email"), 400

    reminder_message = generate_reminder_message(user_email)
    if "Error" in reminder_message:
        return jsonify(error=reminder_message)

    send_result = send_email(user_email, "Library Book Return Reminder", reminder_message)
    if "Error" in send_result:
        return jsonify(error=send_result)

    return jsonify(message=send_result), 200

if __name__ == '__main__':
    app.run(port=8080, debug=True)
