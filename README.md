# Policy Q&A Assistant

A minimal LangChain RAG (Retrieval-Augmented Generation) implementation for querying company policy documents.

## Architecture

1. **Document Loading**: Loads PDF policy documents from the current directory
2. **Text Chunking**: Splits documents into manageable chunks (1000 chars with 200 char overlap)
3. **Embedding**: Converts text chunks into vector embeddings using OpenAI
4. **Vector Store**: Stores embeddings in Chroma (local, persistent vector database)
5. **Retrieval**: Finds most relevant document chunks for each question
6. **Generation**: Uses LLM to generate answers based only on retrieved context
7. **Citation**: Always returns source document names

## Features

- ✅ **No Memory**: Each query is independent
- ✅ **No Agents**: Direct retrieval and generation
- ✅ **No Retries**: Single-pass processing
- ✅ **Strict No-Guessing**: LLM instructed to say "I don't know" if answer not in context
- ✅ **Source Citation**: Always returns which policy documents were used
- ✅ **Web Interface**: Simple Streamlit chat interface

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set your OpenAI API key:
```powershell
# Windows PowerShell (current session only)
$env:OPENAI_API_KEY="your-api-key-here"

# For permanent setup, add to Windows environment variables
```

3. Run the web interface:
```bash
streamlit run app.py
```

Or run the command-line version:
```bash
python policy_qa_assistant.py
```

## Usage

### Web Interface (Recommended)

Run `streamlit run app.py` and open your browser to the URL shown (usually `http://localhost:8501`).

- Ask questions in the chat interface
- View source citations in the expandable "Sources" section
- Clear chat history using the sidebar button

### Command-Line Interface

The script will:
1. Load all PDF files matching `*Policy*.pdf` or `*policy*.pdf` patterns
2. Create/load the vector store
3. Enter an interactive Q&A loop

Type questions about company policies, and receive answers with source citations.

Type `quit` or `exit` to stop.

## Current Policy Documents

- NexaStream Expense Policy.pdf
- NexaStream Solutions vacation policy.pdf
- NexaStream Solutions work from home policy.pdf
