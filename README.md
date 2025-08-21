# Chatbot Provider

A FastAPI-based web service for creating AI-powered chatbots from any website URL using Google's Gemini models and LangChain. The service scrapes website content, chunks and embeds it, and enables retrieval-augmented generation (RAG) for answering user queries.

## Features
- Scrape and process website content
- Chunk and embed text using Google Gemini embeddings
- Store content, chunks, and embeddings in SQLite
- Retrieve relevant content chunks for queries
- Chat endpoint using Gemini LLM (RAG)
- CORS support for frontend integration

## Endpoints
### 1. Create Chatbot
`POST /create-chatbot`
- **Body:** `{ "url": "https://example.com" }`
- Scrapes the URL, chunks and embeds content, stores in DB, returns chatbot ID.

### 2. Retrieve Chunks
`GET /retrieve-chunks/{chatbot_id}?query=...`
- Returns top relevant content chunks for a query.

### 3. Chat with Chatbot
`GET /chat/{chatbot_id}?query=...`
- Returns an AI-generated answer using RAG (context + Gemini LLM).

## Setup
1. Clone the repo and navigate to the project folder.
2. Create a `.env` file with your Google API key:
   ```
   GOOGLE_API_KEY=your_google_api_key_here
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Run the FastAPI server:
   ```
   uvicorn main:app --reload
   ```

## File Structure
- `main.py` - FastAPI app and endpoints
- `database.py` - SQLAlchemy models and DB setup
- `checkmodels.py` - Utility to list available Gemini models
- `chatbot_data.db` - SQLite database

## Notes
- Requires a valid Google API key for Gemini models.
- Designed for local development; adjust CORS and DB settings for production.

## License
MIT
