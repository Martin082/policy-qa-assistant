# Architecture Explanation

## Overview
This is a minimal RAG (Retrieval-Augmented Generation) system for answering questions about company policy documents.

## Architecture Flow (Plain English)

### 1. Document Loading Phase
- **What happens**: The system scans the current directory for PDF files matching policy patterns (`*Policy*.pdf`)
- **Why**: We need to read the actual policy text to answer questions about it
- **Output**: A list of document objects, each containing text from a page of a PDF, with metadata tracking which file it came from

### 2. Text Chunking Phase
- **What happens**: Each document is split into smaller pieces (chunks) of ~1000 characters
- **Why**: 
  - LLMs have token limits, so we can't send entire documents at once
  - Breaking into chunks allows finding specific relevant sections
  - Overlapping chunks (200 chars) preserve context at boundaries
- **Output**: Many smaller text chunks, each tagged with its source document

### 3. Embedding Phase
- **What happens**: Each text chunk is converted into a numerical vector (embedding) using OpenAI's embedding model
- **Why**: 
  - Computers can't directly compare text for similarity
  - Embeddings convert text into numbers that capture semantic meaning
  - Similar meaning = similar numbers = easy to find with math
- **Output**: A vector (list of numbers) for each chunk representing its meaning

### 4. Vector Storage Phase
- **What happens**: All embeddings are stored in Chroma, a local vector database
- **Why**: 
  - Need fast lookup: "find chunks similar to my question"
  - Chroma can search millions of vectors quickly
  - Persists to disk so we don't have to rebuild every time
- **Output**: A searchable database mapping embeddings to text chunks + source info

### 5. Question Processing Phase
- **What happens**: When you ask a question:
  1. Question is converted to an embedding (same process as step 3)
  2. Chroma searches for the 3 most similar chunks in the database
  3. Those chunks + source metadata are retrieved
- **Why**: 
  - We want answers based on actual policy text, not general knowledge
  - Similarity search finds relevant sections automatically
  - Top 3 chunks give enough context without overwhelming the LLM
- **Output**: The 3 most relevant text chunks + which documents they came from

### 6. Answer Generation Phase
- **What happens**: 
  1. The retrieved chunks are combined with your question
  2. Everything is sent to an LLM (GPT-3.5-turbo) with strict instructions:
     - "Answer ONLY using the provided context"
     - "If answer not in context, say 'I don't know'"
     - "Always mention which policy document you're citing"
  3. LLM generates an answer following these rules
- **Why**: 
  - LLM understands natural language and can synthesize information
  - Strict prompting prevents hallucination/guessing
  - Temperature=0 makes responses deterministic
- **Output**: A text answer based solely on the retrieved chunks

### 7. Response Formatting Phase
- **What happens**: The answer and source document names are formatted nicely
- **Why**: Users need to know where information came from for verification
- **Output**: Formatted response showing answer + source citations

## Key Design Decisions

### Why No Memory?
- Each question is independent
- Prevents context bleeding between unrelated questions
- Simpler implementation (no conversation state management)

### Why No Agents?
- Direct retrieval → generation is sufficient
- Agents add complexity (tool selection, planning, execution loops)
- For Q&A, we don't need reasoning about which tools to use

### Why No Retries?
- If retrieval fails, we can't recover by retrying (data is fixed)
- If generation fails, user can rephrase (better UX than automatic retries)
- Simpler error handling

### Why Strict No-Guessing?
- Policy questions need accuracy
- Wrong policy information could cause real problems
- Better to say "I don't know" than make something up

### Why Always Return Sources?
- Transparency: users can verify answers
- Trust: know which policy document contains the info
- Debugging: understand what the system actually retrieved

## Data Flow Diagram

```
[Policy PDFs] 
    ↓ (load)
[Document Objects]
    ↓ (chunk)
[Text Chunks]
    ↓ (embed)
[Vector Embeddings]
    ↓ (store)
[Chroma Vector DB]
    ↓ (user question)
[Question Embedding]
    ↓ (similarity search)
[Top 3 Relevant Chunks + Sources]
    ↓ (combine with question)
[LLM Prompt]
    ↓ (generate)
[Answer + Sources]
    ↓ (format)
[Formatted Response]
```

## Technology Stack

- **LangChain**: Orchestration framework (loaders, chains, prompts)
- **OpenAI**: Embeddings (text→vectors) + LLM (GPT-3.5-turbo)
- **Chroma**: Vector database (local, persistent, fast similarity search)
- **PyPDF**: PDF text extraction




