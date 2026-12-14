from dotenv import load_dotenv
from google import genai
import numpy as np
from pathlib import Path

load_dotenv() # Loads the api key from the .env file
client = genai.Client() # Takes the api key

text_folder = Path(__file__).resolve().parent # To include a specific folder type " / *directory_name* at the last"

# Creating a data base called chunks that stores all the .txt files

chunks = [
    file.read_text(encoding= "utf-8")
    for file in text_folder.glob("*.txt") # Change glob to rglob if the text files are in a subfolder
]

# Embedding a given document: str and returning a numpy array with the emebeded file and the type of the file

def embed(text: str, task_type: str) -> np.ndarray:
    result = client.models.embed_content(
        model= "gemini-embedding-001",
        contents= text,
        config={"task_type": task_type},
    )
    
    return np.array(result.embeddings[0].values, dtype=np.float32)

# Creating a vector space to store the embeded files

document_vectors = np.vstack([
    embed(chunck,"RETRIEVAL_DOCUMENT") for chunck in chunks
])

def retrieve(question: str, top_k: int = 2) -> list[str]:
    query_vector = embed(question, "RETRIEVAL_QUERY") # Embeding the query in the same way
    
    # Storing the similarity scores of all the documents with the query using cosine similarity
    
    scores = document_vectors @ query_vector/(
        np.linalg.norm(document_vectors, axis= 1)*
        np.linalg.norm(query_vector)
    )
    
    best = np.argsort(scores)[::-1][:top_k] # Storing the top k best choices
    
    return (chunks[i] for i in best)

question = input("Enter some query: ") # Taking the query
context = "\n".join(retrieve(question)) # Creating the context to feed to the LLM

# Generating response with reference to the context

response = client.models.generate_content(
    model= "gemini-3.8-flash",
    contents=f"Answer using this context{context}, Question: {question} and give response no context provided for the given query if the query is not related to any of the contents provided"
)

print(response.text)
