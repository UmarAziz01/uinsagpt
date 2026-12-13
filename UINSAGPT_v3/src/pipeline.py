"""Pipeline RAG UINSAGPT v3: retriever hybrid -> prompt ChatML -> Qwen2.5+LoRA."""

from . import config as C
from .generator import format_answer
from .prompt_template import is_refusal
from .retriever import HybridRetriever


class UinsaGPT:
    """Antarmuka tanya-jawab untuk aplikasi dan evaluasi."""

    def __init__(self, retriever=None, generator=None, use_dense=True):
        self.retriever = retriever if retriever is not None else HybridRetriever(
            use_dense=use_dense)
        self.generator = generator

    def retrieve(self, question: str, k: int = None):
        return self.retriever.search(question, k=k)

    def ask(self, question: str, k: int = None, top_k_context: int = None,
            include_sources: bool = True) -> dict:
        """Jawab satu pertanyaan dan kembalikan jawaban beserta sumbernya."""
        hits = self.retrieve(question, k=k)
        top_k_context = C.TOP_K_CONTEXT if top_k_context is None else top_k_context
        ctx = [h['chunk'] for h in hits[:top_k_context]]
        if self.generator is None:
            # Tanpa model: jawaban ekstraktif dari potongan konteks (baseline).
            answer = ' '.join(c.get('text', '') for c in ctx)[:600]
        else:
            answer = self.generator.generate(question, ctx)
        answer = format_answer(answer, ctx if include_sources else None)
        return {
            'answer': answer,
            'question': question,
            'refused': is_refusal(answer),
            'sources': hits,
            'context': ctx,
        }

    def ask_batch(self, questions, k: int = None, top_k_context: int = None) -> list:
        """Jawab banyak pertanyaan sekaligus."""
        top_k_context = C.TOP_K_CONTEXT if top_k_context is None else top_k_context
        all_hits = self.retriever.search_batch(questions, k=k)
        ctxs = [[h['chunk'] for h in hits[:top_k_context]] for hits in all_hits]
        if self.generator is None:
            answers = [' '.join(c.get('text', '') for c in cs)[:600] for cs in ctxs]
        else:
            answers = self.generator.generate_batch(questions, ctxs)
        out = []
        for hits, answer, ctx in zip(all_hits, answers, ctxs):
            answer = format_answer(answer, ctx)
            out.append({'answer': answer, 'refused': is_refusal(answer),
                        'sources': hits, 'context': ctx})
        return out
