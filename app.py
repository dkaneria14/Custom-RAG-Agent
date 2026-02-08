from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS
import os
import sys
from dotenv import load_dotenv

# Add source-code directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'source-code'))

from chat_service import chat_service

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'your-secret-key-here-change-in-production')
CORS(app)

# Initialize the database on startup
print("Initializing vector database...")
try:
    chat_service.initialize_database()
except Exception as e:
    print(f"Warning: Could not initialize database: {e}")

@app.route('/')
def index():
    return render_template('chat.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        user_query = data.get('message', '')

        if not user_query:
            return jsonify({'error': 'No message provided'}), 400

        # Get chat history from session
        if 'chat_history' not in session:
            session['chat_history'] = []

        chat_history = session['chat_history']

        # Get response from chat service with history
        result = chat_service.get_response(user_query, chat_history)

        # Update chat history in session
        chat_history.append({'role': 'user', 'content': user_query})
        chat_history.append({'role': 'assistant', 'content': result['response']})

        # Keep only last 10 messages (5 exchanges) to avoid token limits
        if len(chat_history) > 10:
            chat_history = chat_history[-10:]

        session['chat_history'] = chat_history
        session.modified = True

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    """Get current chat history from session"""
    chat_history = session.get('chat_history', [])
    return jsonify({'history': chat_history})

@app.route('/api/reset', methods=['POST'])
def reset_session():
    session.clear()
    return jsonify({'message': 'Session reset successfully'})

if __name__ == '__main__':
    # Initialize database only once in main process
    print("Initializing vector database...")
    try:
        chat_service.initialize_database()
    except Exception as e:
        print(f"Warning: Could not initialize database: {e}")

    app.run(debug=True, host='0.0.0.0', port=5001)
