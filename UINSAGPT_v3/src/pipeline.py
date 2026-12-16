"""Pipeline RAG UINSAGPT v3: retriever hybrid -> prompt ChatML -> Qwen2.5+LoRA.

Di atas jalur RAG, ada tiga lapis fallback (lihat `src/fallback.py`) supaya
sistem tetap menjawab tanpa training ulang:

  A. Kecocokan langsung ke knowledge base - jawaban kurasi dipakai apa adanya.
  B. Fakta inti UINSA disisipkan di depan konteks retrieval.
  C. Saat jawaban tetap ditolak, tawarkan pertanyaan yang bisa dijawab.
"""

from . import config as C
from .prompt_template import is_refusal
from .retriever import HybridRetriever


class UinsaGPT:
    """Antarmuka tanya-jawab untuk aplikasi dan evaluasi."""

    def __init__(self, retriever=None, generator=None, use_dense=True,
                 fallback=None):
        self.retriever = retriever if retriever is not None else HybridRetriever(
            use_dense=use_dense)
        self.generator = generator
        self._fallback = fallback

    @property
    def fallback(self):
        """Mesin fallback; dibuat malas supaya impor modul tetap ringan."""
        if self._fallback is None:
            from .fallback import FallbackEngine
            self._fallback = FallbackEngine()
        return self._fallback

    def retrieve(self, question: str, k: int = None):
        return self.retriever.search(question, k=k)

    # ------------------------------------------------------------------ core
    def _answer_from_kb(self, match):
        """Jawaban langsung dari knowledge base, tanpa memanggil model."""
        jawaban = ' '.join(str(match.answer).split())
        sumber = str(match.source or '').strip()
        if sumber and sumber.lower() not in ('nan', '-'):
            jawaban += '\n\nSumber: %s' % sumber
        return jawaban

    def _answer(self, question: str, hits, top_k_context=None,
                include_sources=True, use_fallback=True, num_beams=None):
        """Susun jawaban satu pertanyaan dari hasil retrieval + fallback."""
        top_k_context = C.TOP_K_CONTEXT if top_k_context is None else top_k_context
        ctx = [h['chunk'] for h in hits[:top_k_context]]
        use_fallback = use_fallback and C.USE_FALLBACK
        fb = self.fallback if use_fallback else None
        route = 'rag'

        # Lapis A: kecocokan kuat ke knowledge base -> jawaban tanpa model.
        if fb is not None:
            m = fb.best(question, min_score=C.KB_MATCH_STRONG)
            if m is not None:
                return {
                    'answer': self._answer_from_kb(m),
                    'question': question,
                    'refused': False,
                    'route': 'kb',
                    'kb_match': m,
                    'sources': hits,
                    'context': [],
                }

        # Lapis B: fakta inti selalu mendahului konteks hasil retrieval.
        prompt_ctx = ctx
        if fb is not None:
            core = fb.core_chunk()
            if core:
                prompt_ctx = [core] + ctx

        if self.generator is None:
            # Tanpa model: jawaban ekstraktif dari potongan konteks (baseline).
            answer = ' '.join(c.get('text', '') for c in prompt_ctx)[:600]
        else:
            answer = self.generator.generate(question, prompt_ctx,
                                             num_beams=num_beams)
        # Impor torch hanya saat model benar-benar dipakai, supaya pipeline
        # (dan aplikasi) bisa jalan di mesin tanpa torch.
        from .generator import format_answer
        answer = format_answer(answer, prompt_ctx if include_sources else None)

        # Lapis C: jawaban ditolak -> pakai knowledge base, atau tawarkan
        # pertanyaan yang bisa dijawab.
        if fb is not None and is_refusal(answer):
            m = fb.best(question, min_score=C.KB_MATCH_MIN, min_coverage=0.5)
            if m is not None:
                return {
                    'answer': self._answer_from_kb(m),
                    'question': question,
                    'refused': False,
                    'route': 'kb',
                    'kb_match': m,
                    'sources': hits,
                    'context': ctx,
                }
            if C.REFUSAL_SUGGESTIONS:
                saran = fb.suggestions(question, n=3)
                if saran:
                    answer += ('\n\nPertanyaan yang bisa dijawab: %s'
                               % '; '.join(saran))
            route = 'rak'
        return {
            'answer': answer,
            'question': question,
            'refused': is_refusal(answer),
            'route': route,
            'kb_match': None,
            'sources': hits,
            'context': ctx,
        }

    # ------------------------------------------------------------------ api
    def ask(self, question: str, k: int = None, top_k_context: int = None,
            include_sources: bool = True, use_fallback: bool = True,
            num_beams: int = None) -> dict:
        """Jawab satu pertanyaan dan kembalikan jawaban beserta sumbernya."""
        hits = self.retrieve(question, k=k)
        return self._answer(question, hits, top_k_context=top_k_context,
                            include_sources=include_sources,
                            use_fallback=use_fallback, num_beams=num_beams)

    def ask_batch(self, questions: list, k: int = None,
                  top_k_context: int = None, use_fallback: bool = True,
                  num_beams: int = None) -> list:
        """Jawab banyak pertanyaan sekaligus."""
        top_k_context = C.TOP_K_CONTEXT if top_k_context is None else top_k_context
        all_hits = self.retriever.search_batch(questions, k=k)
        out = []
        for question, hits in zip(questions, all_hits):
            out.append(self._answer(question, hits, top_k_context=top_k_context,
                                    use_fallback=use_fallback,
                                    num_beams=num_beams))
        return out
