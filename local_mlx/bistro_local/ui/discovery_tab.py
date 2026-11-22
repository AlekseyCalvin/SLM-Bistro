"""Hub exploration across tasks and release scales, plus persistent bookmarks without downloads."""
from __future__ import annotations

import json

from ..lean import registry as gr

from bistro.ui.common import ctl, out, split, sub
from .. import hub_catalog as H

HINTS = {
    "Hub Filters": "Comma-separated Hub tags, e.g. `custom_code`, `peft`, `text-generation`, a language, a license "
                   "or architecture. Search and Inspect fetch metadata only; choosing a result does not download weights.",
    "Collection Slug": "Favorites persist locally. Sync explicitly adds Hub repositories to this collection; it "
                       "preserves other items and skips local filesystem paths. Private collections use the shared sign-in.",
}

TASKS = ["", "text-generation", "image-text-to-text", "automatic-speech-recognition", "text-to-audio",
         "feature-extraction", "sentence-similarity", "text-ranking", "text-classification",
         "token-classification", "document-question-answering", "visual-question-answering", "any-to-any"]


def _rows(entries):
    return [[e["id"], e["kind"], e.get("task", ""), e.get("library", ""), e.get("parameters", 0),
             e.get("downloads", 0), e.get("likes", 0), e.get("updated", "")] for e in entries]


def _search(query, kind, task, author, tags, fmt, sort, limit):
    found = H.search(H.Search(query, kind, task, author, tags, fmt, sort, int(limit)))
    return _rows(found), gr.update(choices=[e["id"] for e in found], value=found[0]["id"] if found else None)


def _favorites():
    entries = H.favorites()
    return ([[e["id"], e["kind"], ", ".join(e["tags"]), e["note"]] for e in entries],
            gr.update(choices=[(f"{e['kind']} · {e['id']}", json.dumps([e["id"], e["kind"]])) for e in entries], value=None))


def _save(repo, kind, note, tags):
    H.favorite(repo, kind, note, [t.strip() for t in tags.split(",") if t.strip()])
    return (*_favorites(), f"Saved {repo}")


def _route(repo, kind):
    if kind == "dataset":
        return gr.skip(), gr.skip(), gr.update(value=repo), "Dataset selected in ATELIER"
    if kind == "adapter":
        return gr.skip(), gr.update(value=repo), gr.skip(), "Adapter selected in the BISTRO mixer"
    return gr.update(value=repo), gr.skip(), gr.skip(), "Model selected in BISTRO; Load / Inspect or send a message"


def build_discovery_tab(bw, tw):
    with gr.Tab("◉ DISCOVER"):
        with split():
            with ctl():
                sub("hugging face hub")
                query = gr.Textbox(label="Search Hub", placeholder="checkpoint name, specialization or architecture")
                with gr.Row():
                    kind = gr.Radio(["model", "adapter", "dataset"], value="model", label="Repository Kind")
                    fmt = gr.Dropdown(["all", "mlx", "gguf", "safetensors"], value="all", label="Format")
                task = gr.Dropdown(TASKS, value="", allow_custom_value=True, label="Task")
                author = gr.Textbox(label="Author / Organization", placeholder="blank = everyone")
                tags = gr.Textbox(label="Hub Filters", placeholder="custom_code, peft, language, license …")
                with gr.Row():
                    sort = gr.Dropdown(["trending_score", "last_modified", "created_at", "downloads", "likes"],
                                       value="trending_score", label="Sort")
                    limit = gr.Slider(1, 100, value=30, step=1, label="Results")
                search = gr.Button("Search Metadata", variant="primary")
                result = gr.Dropdown(label="Repository", allow_custom_value=True)
                with gr.Row():
                    inspect = gr.Button("Inspect Files / Config")
                    use = gr.Button("Use Selection")
                note = gr.Textbox(label="Favorite Note")
                favorite_tags = gr.Textbox(label="Favorite Tags")
                favorite = gr.Button("☆ Favorite")
                status = gr.Markdown()
            with out():
                table = gr.Dataframe(headers=["repository", "kind", "task", "library", "parameters", "downloads",
                                               "likes", "updated"], wrap=False, max_height=340, interactive=False)
                details = gr.Code(language="json", label="Repository Metadata", lines=10, interactive=False)
        with gr.Accordion("Favorites · Local and Hub", open=True):
            favorites = gr.Dataframe(headers=["repository", "kind", "tags", "note"], interactive=False, max_height=250)
            saved = gr.Dropdown(label="Favorite")
            with gr.Row():
                refresh = gr.Button("Refresh Favorites")
                use_saved = gr.Button("Use Favorite")
                remove = gr.Button("Remove Local Favorite")
            with gr.Accordion("Hub Collection", open=False):
                slug = gr.Textbox(label="Collection Slug", placeholder="user/title-hash")
                with gr.Row():
                    push = gr.Button("Sync Favorites to Collection")
                    pull = gr.Button("Import Collection Favorites")
                title = gr.Textbox(label="New Collection Title")
                private = gr.Checkbox(value=True, label="Private Collection")
                create = gr.Button("Create Collection")
    search.click(_search, [query, kind, task, author, tags, fmt, sort, limit], [table, result], api_name="hub_search")
    inspect.click(lambda r, k: json.dumps(H.inspect(r, k), ensure_ascii=False, indent=2, default=str),
                  [result, kind], details, api_name="hub_inspect")
    use.click(_route, [result, kind], [bw.custom_repo, bw.peft_repo1, tw.hub_dataset, status], api_name=False)
    favorite.click(_save, [result, kind, note, favorite_tags], [favorites, saved, status], api_name="favorite_save")
    refresh.click(_favorites, None, [favorites, saved], api_name="favorites_list")
    use_saved.click(lambda s: _route(*json.loads(s)), saved, [bw.custom_repo, bw.peft_repo1, tw.hub_dataset, status], api_name=False)
    def delete(s):
        H.unfavorite(*json.loads(s))
        return _favorites()
    remove.click(delete, saved, [favorites, saved], api_name="favorite_remove")
    push.click(lambda s: f"Synced {H.sync_collection(s)} favorites; other collection items preserved", slug, status,
               api_name="favorites_sync")
    def import_favorites(s):
        n = H.import_collection(s)
        return (*_favorites(), f"Imported {n} favorites")
    pull.click(import_favorites, slug, [favorites, saved, status], api_name="favorites_import")
    create.click(H.create_collection, [title, private], slug, api_name="favorites_collection")
