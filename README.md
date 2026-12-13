# RAG-pipeline-Implementation
Practicing the implementation of RAG pipelines

# Gemini RAG Pipeline

A small Python project that demonstrates **retrieval-augmented generation (RAG)** with Google Gemini. It turns text passages into embedding vectors, finds passages related to a question, and gives those passages to Gemini to help it answer.

## How it works

1. Read text documents and split them into chunks.
2. Create an embedding for each chunk using Gemini.
3. Embed a question and compare it with the document vectors.
4. Retrieve the most similar chunks.
5. Send the retrieved context and question to Gemini to generate an answer.

## Requirements

- Python 3.10 or newer
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/)

## Setup

Install the Python packages:

```bash
pip install google-genai numpy python-dotenv
```

Create a `.env` file in the project folder:

```env
GEMINI_API_KEY=your_api_key_here
```

Keep your key private. Add `.env` to `.gitignore` so it isn’t committed to GitHub.

## Project structure

```text
RAG-pipeline-Implementation/
├── main.py
├── .env                 # Your private API key; do not commit
├── .gitignore
└── texts/
    ├── document-one.txt
    └── document-two.txt
```

Put the `.txt` documents you want to search in the `texts/` folder.

## Run

From the project folder, run:

```bash
python main.py
```

When prompted, enter a question related to the documents in `texts/`.

## Notes

- This is a learning project. Its vector index is held in memory, so it is rebuilt when the script runs and is not saved between runs.
- Retrieval quality depends on how documents are split into chunks.
- Gemini API models and usage limits depend on your Google AI Studio project.
- Do not commit API keys, `.env` files, or other secrets.

## Possible improvements

- Save vectors in a persistent vector database such as Chroma or FAISS.
- Store source filenames and chunk metadata with each vector.
- Add support for PDF and Markdown documents.
- Add citations that identify which document passages were used.

## License

Add a license here if you plan to share or reuse this project.