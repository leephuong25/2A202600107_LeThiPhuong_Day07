from typing import Callable

from .store import EmbeddingStore


class KnowledgeBaseAgent:
    """
    An agent that answers questions using a vector knowledge base.

    Retrieval-augmented generation (RAG) pattern:
        1. Retrieve top-k relevant chunks from the store.
        2. Build a prompt with the chunks as context.
        3. Call the LLM to generate an answer.
    """

    def __init__(self, store: EmbeddingStore, llm_fn: Callable[[str], str]) -> None:
        self.store = store
        self.llm_fn = llm_fn

    def answer(self, question: str, top_k: int = 3) -> str:
        """
        Answering strategy:
        1. Retrieve top-k relevant chunks.
        2. Build prompt context.
        3. Call LLM with full context.
        """
        # 1. Retrieve
        results = self.store.search(question, top_k=top_k)
        
        # 2. Build prompt
        context = "\n\n".join([res["content"] for res in results])
        prompt = f"""Use the following pieces of retrieved context to answer the question. 
If you don't know the answer, just say that you don't know. 
Use three sentences maximum and keep the answer concise.

Context:
{context}

Question: {question}

Answer:"""

        # 3. Call LLM
        return self.llm_fn(prompt)
