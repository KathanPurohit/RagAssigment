import re
from collections import Counter
from typing import List

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

# Create the embedding model ONCE
embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview"
)


def get_dense_embeddings(
    texts: List[str],
    batch_size: int = 100,
) -> List[List[float]]:
    """
    Generate dense embeddings in batches.
    """

    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        batch_embeddings = embedding_model.embed_documents(batch)

        all_embeddings.extend(batch_embeddings)

    return all_embeddings


def get_embedding_dimension() -> int:
    """
    Returns the embedding dimension automatically.
    """

    vector = embedding_model.embed_query("dimension test")

    return len(vector)


def get_sparse_embeddings(
    texts: List[str],
    batch_size: int = 100,
) -> List[dict]:
    """
    Simple TF sparse embeddings.
    """

    vocabulary = set()

    for text in texts:
        tokens = re.findall(r"\b\w+\b", text.lower())
        vocabulary.update(tokens)

    vocabulary = sorted(vocabulary)

    word_to_idx = {
        word: idx
        for idx, word in enumerate(vocabulary)
    }

    sparse_vectors = []

    for text in texts:

        tokens = re.findall(r"\b\w+\b", text.lower())

        counts = Counter(tokens)

        total = len(tokens)

        indices = []
        values = []

        for word, count in counts.items():

            indices.append(
                word_to_idx[word]
            )

            values.append(
                count / total if total else 0
            )

        sparse_vectors.append(
            {
                "indices": indices,
                "values": values,
            }
        )

    return sparse_vectors