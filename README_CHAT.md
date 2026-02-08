# RAG Chatbot Web Interface

A web-based chat interface for your RAG (Retrieval-Augmented Generation) application.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Make sure your `.env` file has your OpenAI API key:
```
URL=your-local-tiny-llama-url-here
```

## Running the Application

Start the Flask server:
```bash
python app.py
```

The application will:
- Initialize the vector database with documents from `data/books/`
- Start the web server on `http://localhost:5000`

## Using the Chat Interface

1. Open your browser and go to: `http://localhost:5000`
2. Type your questions in the input field and press Enter or click "Send"
3. The chatbot will search the vector database and provide answers with sources
4. Click "Exit Session" button to end the session (this clears your session data)

## Features

- Modern, responsive chat interface
- Real-time messaging with loading indicators
- Source attribution for answers
- Session management with exit functionality
- Handles both context-based and general questions

## API Endpoints

- `GET /` - Chat interface
- `POST /api/chat` - Send a message and get response
- `POST /api/reset` - Reset the session
