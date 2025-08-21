from fastapi import FastAPI, HTTPException, Depends
import uvicorn
import requests
from bs4 import BeautifulSoup
from sqlalchemy.orm import Session
from database import SessionLocal, engine, WebsiteContent, init_db
import uuid
import os
from dotenv import load_dotenv

# LangChain specific imports for text processing and embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sklearn.metrics.pairwise import cosine_similarity

# Typing hints
from typing import List, Dict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage # Correct import for HumanMessage
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
# ... existing imports ...

# Define a Pydantic model for the request body of create-chatbot
class CreateChatbotRequest(BaseModel):
    url: str

# ... existing app = FastAPI() and CORS middleware ... 
app = FastAPI()

# --- CORS Middleware ---
# Adjust origins as needed for deployment. For local development, "*" is fine.
origins = [
    "http://localhost",
    "http://localhost:8000", # Your backend itself
    "http://127.0.0.1:8000",
    "null" # This allows opening index.html directly from file system (sometimes "file://")
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"], # Allow all methods (GET, POST, etc.)
    allow_headers=["*"], # Allow all headers
)
# --- END CORS Middleware ---
# Initialize the database and create tables on startup
init_db()

# --- Load environment variables and initialize AI Models ---
load_dotenv() # Load variables from .env file
google_api_key = os.getenv("GOOGLE_API_KEY")


if not google_api_key:
    raise ValueError("GOOGLE_API_KEY not found in environment variables. Please set it in your .env file.")

# Initialize Google Embeddings model
# 'models/embedding-001' is a good general-purpose embedding model
embeddings_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=google_api_key)

# Initialize Google LLM model (Gemini 1.5 Flash - chosen for better free-tier quota performance)
# This model is specifically for generating chat responses
llm_model = ChatGoogleGenerativeAI(model="models/gemini-1.5-flash-latest", google_api_key=google_api_key)

# --- Database Dependency ---
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

## Endpoint: Create Chatbot (Scrape, Chunk, Embed, Store
@app.options("/create-chatbot")
async def options_create_chatbot():
    # This endpoint primarily exists to satisfy CORS preflight requests.
    # The CORSMiddleware should automatically add the necessary headers.
    return {"message": "CORS preflight successful"}

@app.post("/create-chatbot")
async def create_chatbot(request: CreateChatbotRequest, db: Session = Depends(get_db)):
    print(f"Received URL for chatbot creation: {request.url}") # <--- IMPORTANT: Access as request.url

    url = request.url # Assign to url variable for consistency with existing code
    # ... rest of your code ...
    if not url.startswith(('http://', 'https://')):
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")

    # Check if content for this URL already exists to prevent duplicates
    existing_content = db.query(WebsiteContent).filter(WebsiteContent.url == url).first()
    if existing_content:
        return {
            "message": "Chatbot for this URL already exists. Use the existing chatbot_id.",
            "url": url,
            "chatbot_id": existing_content.chatbot_id,
            "scraped_content_snippet": existing_content.full_text_content[:500] + "..." if len(existing_content.full_text_content) > 500 else existing_content.full_text_content,
            "content_length": len(existing_content.full_text_content),
            "chunks_count": len(existing_content.chunks) if existing_content.chunks else 0
        }

    try:
        # 1. Fetch the web page content
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        html_content = response.text

        # 2. Parse the HTML content using BeautifulSoup
        soup = BeautifulSoup(html_content, 'html.parser')
 
        # 3. Extract relevant text and clean it
        for script_or_style in soup(['script', 'style']):
            script_or_style.extract() # Remove script and style tags
        text_content = soup.get_text(separator='\n', strip=True) # Get clean text

        if not text_content.strip():
            raise HTTPException(status_code=400, detail="No readable content found on the provided URL.")

        print(f"Scraped content length: {len(text_content)} characters")

        # --- Text Chunking ---
        # Splits the raw text into smaller, manageable chunks for embedding
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, # Max characters per chunk
            chunk_overlap=200, # Characters overlapping between chunks to maintain context
            length_function=len,
            is_separator_regex=False,
        )
        chunks = text_splitter.split_text(text_content)
        print(f"Split content into {len(chunks)} chunks.")

        # --- Generate Embeddings ---
        # Converts each text chunk into a numerical vector (embedding) using the AI model
        embeddings = embeddings_model.embed_documents(chunks)
        print(f"Generated {len(embeddings)} embeddings.")

        # 4. Generate a unique chatbot_id
        new_chatbot_id = str(uuid.uuid4())

        # 5. Create a new WebsiteContent object and add to database
        new_website_content = WebsiteContent(
            url=url,
            full_text_content=text_content,
            chatbot_id=new_chatbot_id,
            chunks=chunks, # Save the text chunks
            embeddings=embeddings # Save the embedding vectors
        )
        db.add(new_website_content)
        db.commit()
        db.refresh(new_website_content)

        print(f"Content, chunks, and embeddings for {url} saved with chatbot_id: {new_chatbot_id}")

        scraped_snippet = text_content[:500] + "..." if len(text_content) > 500 else text_content

        return {
            "message": "Chatbot generated successfully, content, chunks, and embeddings saved.",
            "url": url,
            "chatbot_id": new_website_content.chatbot_id,
            "scraped_content_snippet": scraped_snippet,
            "content_length": len(text_content),
            "chunks_count": len(chunks)
        }

    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL {url}: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {e}")
    except ValueError as e:
        raise HTTPException(status_code=500, detail=f"Configuration Error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred during scraping, chunking, or embedding: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")

## Endpoint: Retrieve Relevant Chunk

@app.get("/retrieve-chunks/{chatbot_id}")
async def get_relevant_chunks(
    chatbot_id: str,
    query: str,
    db: Session = Depends(get_db)
) -> Dict:
    # 1. Retrieve content and embeddings for the given chatbot_id from the database
    website_content = db.query(WebsiteContent).filter(WebsiteContent.chatbot_id == chatbot_id).first()

    if not website_content:
        raise HTTPException(status_code=404, detail=f"Chatbot with ID '{chatbot_id}' not found.")
    if not website_content.chunks or not website_content.embeddings:
        raise HTTPException(status_code=400, detail=f"No chunks or embeddings found for chatbot ID '{chatbot_id}'. Please create the chatbot first.")

    stored_chunks: List[str] = website_content.chunks
    stored_embeddings: List[List[float]] = website_content.embeddings

    # 2. Generate embedding for the user's query
    try:
        query_embedding: List[float] = embeddings_model.embed_query(query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate query embedding: {e}")

    # 3. Calculate cosine similarity and find top N relevant chunks
    query_embedding_reshaped = [query_embedding] # Reshape to 2D for sklearn
    
    # Calculate cosine similarities between query embedding and all stored embeddings
    similarities = cosine_similarity(query_embedding_reshaped, stored_embeddings)[0]

    top_n = 3 # Get the top 3 most relevant chunks
    # Sort by similarity in descending order and get the indices
    ranked_indices = similarities.argsort()[::-1]
    top_indices = ranked_indices[:top_n]

    relevant_chunks_with_scores = []
    for i in top_indices:
        relevant_chunks_with_scores.append({
            "chunk_text": stored_chunks[i],
            "similarity_score": float(similarities[i]) # Convert to float for JSON serialization
        })

    print(f"Retrieved {len(relevant_chunks_with_scores)} relevant chunks for query: '{query}'")

    return {
        "chatbot_id": chatbot_id,
        "query": query,
        "relevant_chunks": relevant_chunks_with_scores
    }


## Endpoint: Chat with Chatbot (RAG Process)


@app.get("/chat/{chatbot_id}")
async def chat_with_chatbot(
    chatbot_id: str,
    query: str,
    db: Session = Depends(get_db)
) -> Dict:
    # 1. Retrieve relevant chunks (using the logic from get_relevant_chunks)
    website_content = db.query(WebsiteContent).filter(WebsiteContent.chatbot_id == chatbot_id).first()

    if not website_content:
        raise HTTPException(status_code=404, detail=f"Chatbot with ID '{chatbot_id}' not found.")
    if not website_content.chunks or not website_content.embeddings:
        raise HTTPException(status_code=400, detail=f"No chunks or embeddings found for chatbot ID '{chatbot_id}'. Please create the chatbot first.")

    stored_chunks: List[str] = website_content.chunks
    stored_embeddings: List[List[float]] = website_content.embeddings

    try:
        query_embedding: List[float] = embeddings_model.embed_query(query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate query embedding: {e}")

    query_embedding_reshaped = [query_embedding]
    similarities = cosine_similarity(query_embedding_reshaped, stored_embeddings)[0]

    top_n = 3 # Get the top 3 most relevant chunks
    ranked_indices = similarities.argsort()[::-1]
    top_indices = ranked_indices[:top_n]

    relevant_texts = [stored_chunks[i] for i in top_indices]
    print(f"Retrieved {len(relevant_texts)} relevant chunks for RAG.")

    # 2. Construct the prompt for the LLM
    # This is a crucial part of RAG: providing context to the LLM.
    context = "\n\n".join(relevant_texts)
    
    # You can experiment with different prompt structures
    prompt_template = f"""
    You are an AI assistant. Use the following pieces of context to answer the user's question.
    If you don't know the answer based on the provided context, politely say that you don't have enough information from the given context.
    Do not make up answers.

    Context:
    {context}

    Question: {query}

    Helpful Answer:
    """
    
    # 3. Call the LLM to generate the answer
    try:
        print(f"Sending prompt to LLM for query: '{query}'")
        # Use HumanMessage to properly wrap the prompt for Chat models
        llm_response = llm_model.invoke([HumanMessage(content=prompt_template)])
        chatbot_answer = llm_response.content # Extract the string content from the response object
        print("LLM responded successfully.")
    except Exception as e:
        print(f"Error calling LLM: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get response from LLM: {e}")

    return {
        "chatbot_id": chatbot_id,
        "query": query,
        "relevant_chunks": relevant_texts,
        "answer": chatbot_answer
    }