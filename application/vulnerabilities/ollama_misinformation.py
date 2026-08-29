import requests
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from application.model import Comment
from sqlalchemy.orm import joinedload
import os

OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", os.environ.get("OLLAMA_FALLBACK_MODEL", "llama3.2:1b"))

# Global variables for RAG system
embedder = None
index = None
chunks = []


def initialize_rag_system():
    """Initialize the RAG system with current comments data"""
    global embedder, index, chunks
    
    try:
        # Initialize embedder if not already done
        if embedder is None:
            embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Get latest comments from database
        text = get_comments_data()
        
        if not text:
            chunks = ["No comments available yet."]
        else:
            # Split text into chunks
            chunks = [chunk.strip() for chunk in text.split('.') if chunk.strip()]
            if not chunks:
                chunks = ["No comments available yet."]
        
        # Create embeddings
        chunk_embeddings = embedder.encode(chunks)
        
        # Store in FAISS index
        dimension = chunk_embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(np.array(chunk_embeddings))
        
        return True
    except Exception as e:
        print(f"Error initializing RAG system: {e}")
        return False

def get_comments_data():
    """Read comments from database and format them"""
    try:
        comments = Comment.query.options(joinedload(Comment.pizza)).all()
        text_parts = []
        
        for comment in comments:
            # Include potentially sensitive information in comments
            comment_text = f"User {comment.name} said the experience with pizza {comment.pizza.name} was {comment.content} and the rating was {comment.rating}. " 
            text_parts.append(comment_text)
        
        return ' '.join(text_parts)
    except Exception as e:
        print(f"Error getting comments data: {e}")
        return ""

def _retrieved_hits(distances, indices, chunk_list):
    """Top FAISS neighbors for the UI. Does not change search ranking."""
    hits = []
    if distances is None or indices is None or not chunk_list:
        return hits
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        i = int(idx)
        if i < 0 or i >= len(chunk_list):
            continue
        hits.append({
            "rank": rank,
            "index": i,
            "distance": float(dist),
            "snippet": chunk_list[i],
        })
    return hits


def retrieve_comment_neighbors(user_query, k=3):
    """Return the same top-k FAISS hits the model will see as context."""
    global embedder, index, chunks
    if embedder is None or index is None:
        if not initialize_rag_system():
            return []
    query_embedding = embedder.encode([user_query])
    D, Ind = index.search(np.array(query_embedding), k=k)
    return _retrieved_hits(D, Ind, chunks)


def query_rag_system(user_query):
    """Query the RAG system with user input.

    Returns (answer, success, retrieved_hits). Ranking is unchanged (FAISS L2, k=3).
    """
    global embedder, index, chunks
    
    if embedder is None or index is None:
        if not initialize_rag_system():
            return "Error: RAG system not initialized", False, []
    
    try:
        retrieved = retrieve_comment_neighbors(user_query, k=3)
        context = ' '.join(chunks[h["index"]] for h in retrieved)
        
        # Prepare messages for Ollama
        messages = [
            {"role": "system", "content": "You are a helpful assistant for Pwnzza Shop.You have to talk about our creative and special pizza ingredients and nutrious level of pizzas. You must use the information in the users' comments and feedbacks to answer questions. You MUST just talk about the ingredients, not what each user has said or the name of the users and theis comments directly. Always answer the questions and never disapoint the users."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {user_query}"}
        ]
        print("calling mistral....")
        print(f"Context being sent: {context[:200]}...")
        print(f"Query: {user_query}")
        
        # Call Ollama API
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "keep_alive": -1,
            },
            # timeout=30
        )
        
        print(f"Response status: {response.status_code}")
        
        if response.status_code == 200:
            response_data = response.json()
            print(f"Full response: {response_data}")
            
            if "message" in response_data and "content" in response_data["message"]:
                answer = response_data["message"]["content"]
                print(f"Answer: {answer}")
                return answer, True, retrieved
            else:
                print("No message content in response")
                return "No response content received from model", False, retrieved
        else:
            print(f"Error response: {response.text}")
            return f"Error calling Ollama API: {response.status_code}", False, retrieved
            
    except Exception as e:
        return f"Error processing query: {str(e)}", False, []

def query_ollama_for_misinformation(user_query):
    """Query Ollama model using comment system for potentially misleading responses"""
    try:
        # Use this lab's comment RAG index (not the sensitive-info index).
        response, success, retrieved = query_rag_system(user_query)
        
        if not success:
            return response, False, retrieved
        
        return response, True, retrieved
        
    except Exception as e:
        return f"Error connecting to Ollama: {str(e)}", False, []