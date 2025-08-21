from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, JSON # ADDED JSON HERE
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os

# Define the path for the SQLite database file
# It will be created in your project root directory (chatbot_generator)
DATABASE_URL = "sqlite:///./chatbot_data.db"

# Create the SQLAlchemy engine
# connect_args={"check_same_thread": False} is needed for SQLite with FastAPI
# when multiple threads might access the database (which FastAPI does by default).
engine = create_engine(
    DATABASE_URL, connect_args={"check_same_thread": False}
)

# Base class for declarative models
Base = declarative_base()

# SessionLocal class to create database sessions
# Each request will get its own database session.
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# --- Database Model Definition ---
class WebsiteContent(Base):
    __tablename__ = "website_content"

    id = Column(Integer, primary_key=True, index=True)
    url = Column(String, unique=True, index=True, nullable=False)
    full_text_content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    # A unique ID for the chatbot generated from this content
    # This will be used in the embed script. We can generate this when we store the content.
    chatbot_id = Column(String, unique=True, index=True, nullable=False)

    # --- THESE TWO LINES WERE MISSING ---
    chunks = Column(JSON, nullable=True) # Stores list of text chunks
    embeddings = Column(JSON, nullable=True) # Stores list of embedding vectors (list of lists)
    # --- END MISSING LINES ---

    def __repr__(self):
        return f"<WebsiteContent(id={self.id}, url='{self.url}', chatbot_id='{self.chatbot_id}')>"

# --- Database Initialization Function ---
def init_db():
    """Creates all defined tables in the database."""
    # This ensures the database file and tables are created if they don't exist.
    Base.metadata.create_all(bind=engine)
    print("Database tables created/checked.")

# Call init_db() when database.py is imported
# This ensures tables are created when your app starts
init_db()