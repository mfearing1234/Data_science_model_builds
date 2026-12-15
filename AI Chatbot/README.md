# RAG chatbot: ask questions about CSV data

This retrieval-augmented generation (RAG) chatbot lets a user upload CSV files and ask questions about them in plain English. It retrieves the most relevant rows from a vector database and passes them to an open-source LLM, so answers are grounded in the user's data rather than the model's general knowledge. Everything runs on free tooling, with no paid API.

## How it works

```text
CSV rows ──► text ("col: value | col: value") ──► embeddings (all-MiniLM-L6-v2) ──► ChromaDB
                                                                                       │
User question ──► embedding ──► 8 nearest rows ◄───────────────────────────────────────┘
                                       │
                                       ▼
             System prompt + chat history + retrieved rows ──► Qwen 2.5 LLM (Hugging Face)
                                                                     │
                                                                     ▼
                                                       Streamed answer in Streamlit
```

1. Ingest: each CSV row is serialized to text and embedded with `sentence-transformers`.
2. Store: embeddings and their source (file name and row number) go into a persistent ChromaDB collection. Re-indexing a file replaces its old rows.
3. Retrieve: the question is embedded, and the 8 most similar rows are returned.
4. Generate: the retrieved rows and the conversation history go to a Qwen 2.5 instruct model through the Hugging Face Inference API. The system prompt tells the model to cite rows by file and row number, show its working for calculations, and say when the data is insufficient instead of guessing.

## Features

- Upload and index CSV files from the sidebar, or bulk-index them from the command line
- A choice of four Qwen 2.5 models (3B, 7B, 72B and Coder 7B) to trade speed for answer quality
- Streaming responses with multi-turn chat memory
- A sidebar showing the indexed row count and source files, with a one-click index reset

## Limitations

Retrieval returns individual rows, so the chatbot is good at lookup questions and weak at questions about the whole dataset, such as totals or averages across every row. Those would need a tool that runs pandas or SQL over the full table.

## Reproduce

1. Get a free Hugging Face token at <https://huggingface.co/settings/tokens>.
2. Install dependencies and add the token:

   ```bash
   pip install -r ../requirements.txt
   cp .env.example .env      # then paste your token after HF_TOKEN=
   ```

3. Optionally, index CSV files from the command line:

   ```bash
   python ingest.py ../                  # every CSV in the repo
   python ingest.py path/to/file.csv     # a single file
   python ingest.py --clear              # wipe the index
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

## Files

| File | Description |
|---|---|
| `app.py` | Streamlit chat UI, retrieval and LLM streaming |
| `ingest.py` | Command-line CSV indexer |
| `.env.example` | Template for the `HF_TOKEN` environment variable |

The `chroma_db/` vector store is created locally on first run and is not committed.
