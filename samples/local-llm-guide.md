# Running Local Models with Ollama

Ollama lets you run both **embedding models** and **chat/coding LLMs** locally on your own machine without sending private documents to external cloud APIs.

## Embedding Models vs Chat Models

- **Embedding models** (such as `nomic-embed-text` or `embeddinggemma`) turn text into numerical vectors. They do not generate conversational answers.
- **Chat / LLM models** (such as `qwen3.5-9b-coder`) read the user's question plus retrieved chunks and generate a natural-language response.

## Avoiding Incompatible Vector Spaces

Different embedding models produce vectors with different dimensions and meanings. You must never mix chunks embedded by two different models in the same vector collection. Whenever you switch embedding models, re-index your documents into a separate collection.

## Choosing Chunk Size and Overlap

- **Smaller chunks (200–400 tokens):** Sharper topic focus, better for pinpoint factual lookup.
- **Larger chunks (600–800 tokens):** More surrounding context, fewer fragmented sentences.
- **Overlap (80–120 tokens):** Prevents important ideas from being cut cleanly in half at a chunk boundary.
