from __future__ import annotations

import json
from ..lean import registry as gr
from bistro.ui import advisor as AD

from .. import paths, retrieval
from ..representations import ENGINE

HINTS = {
    "Retrieval · Embeddings · Reranking": "Local document chunks with semantic search, lexical fusion and an optional "
        "cross-encoder. Only one model stays loaded: chat and retrieval hand memory to each other.",
    "Retrieval Folder": "SQLite indexes hold extracted text, source paths and float32 vectors. Originals stay in place. "
        "A folder change applies to new indexes; it does not move existing ones.",
    "Use Retrieval in Chat": "Search the chosen index before a message, then add numbered passages to the system context. "
        "The chat model uses its chosen backend and cites the sources.",
}


def build_retrieval_panel(B):
    saved = paths.settings().get("rag", {})
    with gr.Accordion("Retrieval · Embeddings · Reranking", open=False):
        name = gr.Textbox(value=saved.get("index", "documents"), label="Retrieval Index")
        folder = gr.Textbox(value=str(retrieval.directory()), label="Retrieval Folder")
        set_folder = gr.Button("Save Retrieval Folder")
        model = gr.Textbox(value=saved.get("model", "BAAI/bge-small-en-v1.5"), label="Embedding Model · Local Path")
        backend = gr.Radio(["auto", "mlx", "mps", "cpu"], value=saved.get("backend", "auto"), label="Embedding Backend")
        files = gr.File(file_count="multiple", type="filepath", label="Documents")
        with gr.Row():
            size = gr.Number(value=1600, precision=0, label="Chunk Characters")
            overlap = gr.Number(value=200, precision=0, label="Overlap Characters")
        build = gr.Button("Build / Replace Index")
        query = gr.Textbox(label="Search / Embedding Text", lines=3)
        with gr.Row():
            k = gr.Slider(1, 20, value=int(saved.get("k", 5)), step=1, label="Retrieved Passages")
            hybrid = gr.Checkbox(value=saved.get("hybrid", True), label="Include Lexical Search")
        reranker = gr.Textbox(value=saved.get("reranker", ""), label="Reranker · Local Path", placeholder="optional")
        with gr.Row():
            search = gr.Button("Search Index")
            embed = gr.Button("Embed Text")
        active = gr.Checkbox(value=saved.get("enabled", False), label="Use Retrieval in Chat")
        apply = gr.Button("Apply Retrieval to Chat")
        results = gr.Code(language="json", label="Retrieved Sources / Vectors", interactive=False, lines=8)
        status = gr.Markdown()
        tips = gr.HTML("", elem_classes=["nx-adv-float"])
    set_folder.click(lambda f: (paths.save_settings(retrieval_dir=f), "Retrieval folder saved")[1], folder, status, api_name=False)
    build.click(lambda n, fs, m, b, s, o: json.dumps(retrieval.build(n, fs or [], m, b, int(s), int(o)), indent=2),
                [name, files, model, backend, size, overlap], results, api_name="retrieval_build")
    search.click(lambda n, q, n_hits, b, h, r: json.dumps(retrieval.search(n, q, int(n_hits), b, h, r), ensure_ascii=False, indent=2),
                 [name, query, k, backend, hybrid, reranker], results, api_name="retrieval_search")
    embed.click(lambda m, q, b: json.dumps({"vectors": ENGINE.embed(m, [q], b).tolist(), "stats": ENGINE.last}, indent=2),
                [model, query, backend], results, api_name="embedding_generate")
    def save(n, m, b, n_hits, h, r, enabled):
        paths.save_settings(rag={"index": n, "model": m, "backend": b, "k": int(n_hits), "hybrid": bool(h),
                                 "reranker": r, "enabled": bool(enabled)})
        return f"Chat retrieval {'enabled' if enabled else 'disabled'} for {n}"
    apply.click(save, [name, model, backend, k, hybrid, reranker, active], status, api_name="retrieval_settings")
    adv = AD.Advisor("retrieval")
    adv.watch(size=size, overlap=overlap, reranker=reranker)
    @adv.rule("size", "overlap", "reranker")
    def coupling(v):
        if v.get("overlap", 0) >= v.get("size", 1):
            return [AD.Tip("Overlap must be smaller than a chunk so indexing advances through the document.", "Bistro retrieval chunker")]
        if v.get("reranker"):
            return [AD.Tip("Reranking loads a checkpoint after embedding, then releases it for chat. Retrieve fewer "
                           "passages when model handover dominates latency.", "oMLX model lifecycle")]
        return []
    adv.wire(B.adv_mode, tips)
