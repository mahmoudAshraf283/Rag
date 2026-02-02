# RAG-Based Library Q&A System

A Flask-based library question-answering system using Retrieval-Augmented Generation (RAG). This application combines semantic search with OpenAI's GPT to answer questions about books and manages library operations like borrowing and returning books.

## Features

- **RAG-based Q&A**: Answers questions about books using embeddings and semantic search
- **Hybrid AI**: Falls back to OpenAI GPT-3.5 for low-confidence queries
- **Library Management**: Borrow and return books with email notifications
- **Email Reminders**: Automatic reminders for book return dates
- **Summarization**: Optional text summarization using T5-small model

## Prerequisites

- Python 3.8+
- OpenAI API key
- Gmail account with App Password (for email notifications)

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd rag
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
   - Copy `.env` file and fill in your credentials:
```env
OPENAI_API_KEY=your_openai_api_key_here
EMAIL_USER=your_email@gmail.com
EMAIL_PASS=your_app_password_here
SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587
```

4. Prepare the data:
   - Run the preprocessing scripts to generate embeddings:
```bash
python preprocessing/chunking.py
python preprocessing/embed.py
```

## Project Structure

```
rag/
├── app.py                  # Main Flask application
├── requirements.txt        # Python dependencies
├── .env                    # Environment variables (not in git)
├── .gitignore             # Git ignore rules
├── chunks.txt             # Text chunks for RAG (generated)
├── embeddings.npy         # Embeddings vectors (generated)
├── borrowed.json          # Borrowed books data
├── data/
│   ├── books.json         # Library catalog
│   ├── categories.txt     # Book categories
│   ├── info.txt          # Book information
│   └── list.txt          # Book listings
├── preprocessing/
│   ├── chunking.py       # Text chunking script
│   └── embed.py          # Embedding generation script
└── templates/
    └── rag_qa.html       # Web interface
```

## Usage

1. Start the Flask server:
```bash
python app.py
```

2. Access the web interface at `http://localhost:5000`

3. Available endpoints:
   - `GET /` - Web interface
   - `POST /ask` - Ask questions about books
   - `POST /borrow_book` - Borrow a book
   - `POST /return_book` - Return a book
   - `POST /remind` - Send return reminder

### API Examples

**Ask a question:**
```bash
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What books do you have in the Fiction category?"}'
```

**Borrow a book:**
```bash
curl -X POST http://localhost:5000/borrow_book \
  -H "Content-Type: application/json" \
  -d '{
    "user_email": "user@example.com",
    "book_name": "The Great Gatsby",
    "days": 14
  }'
```

## Configuration

### Email Setup (Gmail)
1. Enable 2-factor authentication on your Gmail account
2. Generate an App Password: Google Account → Security → App Passwords
3. Use the app password in the `.env` file

### Adjusting AI Behavior
- `SCORE_THRESHOLD` in app.py: Controls when to use OpenAI (default: 0.2)
- Modify `top_n` parameter in `/ask` endpoint to retrieve more/fewer chunks

## Models Used

- **Embeddings**: `all-MiniLM-L6-v2` (SentenceTransformers)
- **Summarization**: `t5-small` (Transformers)
- **Chat**: `gpt-3.5-turbo` (OpenAI)

## Notes

- Ensure `chunks.txt` and `embeddings.npy` are generated before running
- Large files (`embeddings.npy`, `chunks.txt`) are excluded from git
- Email notifications require valid SMTP credentials

## License

MIT
