"""Antarmuka UINSAGPT v3 (Streamlit).

Tiga bagian:
  1. Chat interaktif dengan panel transparansi RAG (konteks, skor BM25/dense,
     RRF, dan URL sumber) - nilai tambah saat presentasi ke dosen.
  2. Mode UAS batch: tempel atau unggah soal, unduh hasil sebagai CSV.
  3. Tab Evaluasi: jalankan retrieval + generation metrics dari UI.
"""

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src.pipeline import UinsaGPT  # noqa: E402

st.set_page_config(page_title='UINSAGPT v3', layout='wide')


@st.cache_resource(show_spinner='Memuat indeks retriever...')
def load_retriever():
    from src.retriever import HybridRetriever

    if not C.DENSE_EMB.exists():
        st.warning('Indeks dense belum ada, retrieval memakai BM25 saja. '
                    'Jalankan `python scripts/build_index.py` untuk menambahkannya.')
    return HybridRetriever(build_dense=False)


@st.cache_resource(show_spinner='Memuat model Qwen2.5 (bisa memakan waktu)...')
def load_generator(base_model, lora_dir, device):
    from src.generator import Generator

    gen = Generator(base_model=base_model, lora_dir=lora_dir, device=device)
    gen.load()
    return gen


def dataframe(df, **kwargs):
    """st.dataframe: width='stretch' di Streamlit baru, use_container_width di lama."""
    try:
        st.dataframe(df, width='stretch', **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kwargs)


with st.sidebar:
    st.title('UINSAGPT v3')
    st.caption('Hybrid RAG (BM25 + E5) + QLoRA Qwen2.5-3B-Instruct')

    device = st.selectbox('Device', ['cpu', 'cuda'],
                           index=0 if C.device() == 'cpu' else 1)
    beams = st.selectbox('Beam search', [1, 2, 4], index=0 if device == 'cpu' else 2,
                          help='1 = greedy (lebih cepat dan hemat memori)')
    base_model = st.text_input('Model dasar', value=C.BASE_MODEL)
    lora_dir = st.text_input('Adapter LoRA', value=str(C.LORA_DIR))
    top_k = st.slider('Jumlah konteks (top-k)', 1, 5, C.TOP_K_CONTEXT)
    show_src = st.checkbox('Tampilkan sumber', value=True)
    st.caption('Data resmi UINSA. Diambil dari korpus hasil crawling portal UINSA.')

    adapter_ok = Path(lora_dir).exists() and (Path(lora_dir) / 'adapter_config.json').exists()
    if not adapter_ok:
        st.warning('Adapter LoRA belum ada. Pakai model dasar dulu, atau '
                    'jalankan notebook 02_finetune_qwen25_3b_qlora di Colab.')

retriever = load_retriever()
bot = UinsaGPT(retriever=retriever, generator=None)


def get_generator():
    """Muat model sekali lalu dipakai ulang (cache Streamlit)."""
    try:
        return load_generator(base_model, lora_dir, device)
    except Exception as e:
        st.warning('Model tidak bisa dimuat (%s). Chatter tetap jalan: jawaban '
                   'diambil dari knowledge base UINSA, dan pertanyaan lain '
                   'dijawab dari potongan dokumen yang ditemukan.' % str(e)[:120])
        return None


tab_chat, tab_uas, tab_eval = st.tabs(['Chat', 'Mode UAS (batch)', 'Evaluasi'])

with tab_chat:
    st.session_state.setdefault('msgs', [])
    for m in st.session_state.msgs:
        with st.chat_message(m['role']):
            st.markdown(m['content'])
    q = st.chat_input('Tanya apa saja tentang UINSA...')
    if q:
        st.session_state.msgs.append({'role': 'user', 'content': q})
        with st.chat_message('user'):
            st.markdown(q)
        with st.chat_message('assistant'):
            with st.spinner('Mencari konteks dan menyusun jawaban...'):
                gen = get_generator()
                bot.generator = gen
                hasil = bot.ask(q, top_k_context=top_k, num_beams=beams)
                answer = hasil['answer']
            st.markdown(answer)
            if hasil['route'] == 'kb':
                st.info('Dijawab langsung dari knowledge base UINSA (%s), '
                        'tanpa memakai model.' % hasil['kb_match'].entry['id'])
            if show_src:
                with st.expander('Lihat Konteks & Skor Retrieval'):
                    st.caption('RRF = 1/(60+rank BM25) + 1/(60+rank dense)')
                    hits = hasil['sources']
                    for i, h in enumerate(hits[:top_k], start=1):
                        c = h['chunk']
                        st.markdown('**[%d] %s**' % (i, c.get('title') or '-'))
                        st.caption('Sumber: %s | kategori: %s' % (
                            c.get('url', '-'), c.get('category', '-')))
                        st.caption('RRF %.5f | BM25 %.3f (rank %s) | dense %.3f (rank %s)'
                                   % (h['score'], h['bm25_score'],
                                      h['bm25_rank'] if h['bm25_rank'] > 0 else '-',
                                      h['dense_score'],
                                      h['dense_rank'] if h['dense_rank'] > 0 else '-'))
                        st.write(c['text'])
        st.session_state.msgs.append({'role': 'assistant', 'content': answer})

with tab_uas:
    st.write('Tempel soal (satu soal per baris) atau unggah file .txt / .csv.')
    txt = st.text_area('Soal UAS', height=220)
    up = st.file_uploader('Unggah soal', type=['txt', 'csv'])
    if st.button('Jawab semua soal', type='primary'):
        if up is not None and up.name.endswith('.csv'):
            df_u = pd.read_csv(up)
            col = 'pertanyaan' if 'pertanyaan' in df_u.columns else df_u.columns[0]
            qs = [q for q in df_u[col].dropna().astype(str).str.strip().tolist() if q]
        elif up is not None:
            qs = [l.strip() for l in up.read().decode('utf-8').splitlines() if l.strip()]
        else:
            qs = [l.strip() for l in txt.splitlines() if l.strip()]
        if not qs:
            st.warning('Belum ada soal.')
            st.stop()

        gen = get_generator()
        bot.generator = gen
        bar = st.progress(0.0)
        rows = []
        for i, qq in enumerate(qs):
            hasil = bot.ask(qq, top_k_context=top_k, num_beams=beams)
            sumber = ', '.join(sorted({h['chunk'].get('url', '')
                                       for h in hasil['sources'][:2]}))
            rows.append({'no': i + 1, 'pertanyaan': qq, 'jawaban': hasil['answer'],
                         'sumber': sumber,
                         'jalur': 'knowledge base' if hasil['route'] == 'kb' else 'RAG'})
            bar.progress((i + 1) / len(qs))
        df = pd.DataFrame(rows)
        dataframe(df)
        st.download_button('Unduh jawaban (CSV)',
                           df.to_csv(index=False).encode('utf-8-sig'),
                           'jawaban_uas.csv', 'text/csv')

with tab_eval:
    st.write('Hitung metrik retrieval (Hit@k, MRR) dan generation '
             '(ROUGE-L, key-fact accuracy) pada set evaluasi.')
    qa_file = st.selectbox('Dataset QA', [str(C.QA_ALL), str(C.SFT_EVAL)])
    limit = st.number_input('Jumlah pertanyaan (0 = semua)', min_value=0, value=0)
    run_gen = st.checkbox('Juga jalankan generation (perlambat)', value=False)
    if st.button('Jalankan evaluasi'):
        from scripts.run_evaluation import run_evaluation

        n = int(limit) if limit else None
        with st.spinner('Menghitung metrik retrieval...'):
            report = run_evaluation(qa_file=qa_file, limit=n, run_generation=run_gen,
                                    top_k=top_k, device=device)
        st.json(report['report'])
        if report.get('detail'):
            dataframe(pd.DataFrame(report['detail']))
