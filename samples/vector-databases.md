# Vector Databases and Similarity Search

A vector database stores high-dimensional embeddings (often 384 to 1,536 numbers per chunk) and indexes them so nearest-neighbour queries return quickly.

## Distance Metrics

- **Cosine Similarity:** Measures the angle between two vectors, ignoring length differences. Ideal for text embeddings.
- **Euclidean Distance (L2):** Measures straight-line distance between two points in vector space.
- **Dot Product:** Fast similarity measure when embeddings are already normalized to unit length.

## ChromaDB vs Qdrant

| Feature | ChromaDB | Qdrant |
|---------|----------|--------|
| Local setup | Embedded Python library | Local binary or Docker |
| Metadata filtering | Built-in `where` filters | Rich payload indexing |
| Best for | Rapid local prototyping | High-scale filtering and production |

## Visualising High-Dimensional Vectors

Humans cannot see 768 dimensions directly, so algorithms like **PCA** and **UMAP** project vectors down to 2D or 3D coordinates for plotting. Importantly, actual retrieval similarity must always use the original high-dimensional vectors, never the 2D/3D projection.
