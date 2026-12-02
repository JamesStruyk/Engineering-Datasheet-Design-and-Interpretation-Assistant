#UI for the datasheet RAG system. Run with: py ui.py
#Put this file in the same folder as query.py, extract.py and the chunks_*.json files.
#
#What it does:
# - lets the user pick one of the known parts
# - if RAG is on and that part isn't the one currently indexed, it re-indexes it first
#   (using the chunks_<part>.json file that was already created by extract.py)
# - lets the user choose RAG or baseline mode (top_k is disabled for baseline)
# - runs the query in a background thread so the window doesn't freeze
# - logs every result using the same log_result() as query.py

import os
import json
import time
import queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import chromadb
import query  # our existing query.py (retrieve, answer_with_RAG, answer_baseline, log_result)

PARTS = ["Crystek_CVHD_950", "Lumimax_L1W33", "YDLidar_GS5"]
DEFAULT_TOP_K = 5


# ---------------------------------------------------------------- indexing helpers
def chunks_path_for(part):
    return f"chunks_{part}.json"


def get_indexed_part():
    """Return which part is currently in the vector DB (or None if empty/unknown).
    Chunk ids look like '<part>_p<page>_text0', so we read one id and strip the suffix."""
    try:
        client = chromadb.PersistentClient(path=query.DB_PATH)
        col = client.get_or_create_collection(query.COLLECTION_NAME)
        got = col.get(limit=1)
        if not got["ids"]:
            return None
        return got["ids"][0].rsplit("_p", 1)[0]
    except Exception:
        return None


def index_part(part, log=print):
    """Same logic as index.py, but callable from the UI. Overwrites the current index."""
    path = chunks_path_for(part)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find {path}. Run 'py extract.py {part}.pdf' first."
        )

    with open(path, "r") as f:
        chunks = json.load(f)
    chunks = [c for c in chunks if c["content"].strip()]
    log(f"Loaded {len(chunks)} chunks from {path}")

    embedder = query.get_embedder()  # reuse the same embedder query.py uses
    client = chromadb.PersistentClient(path=query.DB_PATH)
    try:
        client.delete_collection(query.COLLECTION_NAME)
    except Exception:
        pass
    collection = client.get_or_create_collection(query.COLLECTION_NAME)

    log("Embedding chunks...")
    contents = [c["content"] for c in chunks]
    embeddings = embedder.encode(contents, show_progress_bar=False).tolist()

    collection.upsert(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings,
        documents=contents,
        metadatas=[{"page": c["page"], "type": c["type"]} for c in chunks],
    )

    #query.py caches its collection handle; that one is stale now, so drop it
    query.collection = None
    log(f"Indexed {len(chunks)} chunks for {part}.")


# ---------------------------------------------------------------- the UI
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Datasheet Q&A")
        self.geometry("820x720")
        self.minsize(640, 560)

        self.msgs = queue.Queue()   # worker thread -> UI messages
        self.busy = False

        self.part_var = tk.StringVar(value=PARTS[0])
        self.mode_var = tk.StringVar(value="rag")
        self.topk_var = tk.IntVar(value=DEFAULT_TOP_K)
        self.indexed_var = tk.StringVar(value="Currently indexed: checking...")

        self._build()
        self._on_mode_change()
        self.after(100, self._poll)
        self.after(200, self._refresh_indexed)

    # ---- layout
    def _build(self):
        pad = {"padx": 10, "pady": 5}
        main = ttk.Frame(self, padding=10)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)

        # part selection
        part_box = ttk.LabelFrame(main, text="Part")
        part_box.grid(row=0, column=0, sticky="ew", **pad)
        part_box.columnconfigure(1, weight=1)
        ttk.Label(part_box, text="Datasheet:").grid(row=0, column=0, **pad)
        self.part_combo = ttk.Combobox(
            part_box, textvariable=self.part_var, values=PARTS, state="readonly"
        )
        self.part_combo.grid(row=0, column=1, sticky="ew", **pad)
        ttk.Label(part_box, textvariable=self.indexed_var, foreground="#555").grid(
            row=1, column=0, columnspan=2, sticky="w", **pad
        )

        # mode + RAG settings
        mode_box = ttk.LabelFrame(main, text="Mode")
        mode_box.grid(row=1, column=0, sticky="ew", **pad)
        ttk.Radiobutton(
            mode_box, text="Use RAG (answer from the datasheet)",
            variable=self.mode_var, value="rag", command=self._on_mode_change,
        ).grid(row=0, column=0, sticky="w", **pad)
        ttk.Radiobutton(
            mode_box, text="No RAG (baseline model only)",
            variable=self.mode_var, value="baseline", command=self._on_mode_change,
        ).grid(row=1, column=0, sticky="w", **pad)

        self.rag_frame = ttk.Frame(mode_box)
        self.rag_frame.grid(row=0, column=1, rowspan=2, sticky="w", padx=30)
        ttk.Label(self.rag_frame, text="Chunks to retrieve (top_k):").grid(row=0, column=0, sticky="w")
        self.topk_spin = ttk.Spinbox(
            self.rag_frame, from_=1, to=20, width=5, textvariable=self.topk_var
        )
        self.topk_spin.grid(row=0, column=1, padx=6)
        ttk.Label(self.rag_frame, text="(recommended: 5)", foreground="#555").grid(
            row=1, column=0, columnspan=2, sticky="w"
        )

        # prompt
        prompt_box = ttk.LabelFrame(main, text="Question")
        prompt_box.grid(row=2, column=0, sticky="ew", **pad)
        prompt_box.columnconfigure(0, weight=1)
        self.prompt_text = tk.Text(prompt_box, height=4, wrap="word")
        self.prompt_text.grid(row=0, column=0, sticky="ew", **pad)
        self.prompt_text.bind("<Control-Return>", lambda e: (self._run(), "break")[1])

        # run button + status
        run_row = ttk.Frame(main)
        run_row.grid(row=3, column=0, sticky="ew", **pad)
        run_row.columnconfigure(1, weight=1)
        self.run_btn = ttk.Button(run_row, text="Run (Ctrl+Enter)", command=self._run)
        self.run_btn.grid(row=0, column=0)
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(run_row, textvariable=self.status_var).grid(row=0, column=1, sticky="w", padx=10)
        self.progress = ttk.Progressbar(run_row, mode="indeterminate", length=120)
        self.progress.grid(row=0, column=2)

        # output
        out_box = ttk.LabelFrame(main, text="Output")
        out_box.grid(row=4, column=0, sticky="nsew", **pad)
        main.rowconfigure(4, weight=1)
        out_box.columnconfigure(0, weight=1)
        out_box.rowconfigure(0, weight=1)
        self.output = tk.Text(out_box, wrap="word", state="disabled")
        scroll = ttk.Scrollbar(out_box, command=self.output.yview)
        self.output.configure(yscrollcommand=scroll.set)
        self.output.grid(row=0, column=0, sticky="nsew", padx=(10, 0), pady=10)
        scroll.grid(row=0, column=1, sticky="ns", pady=10, padx=(0, 10))

    # ---- helpers
    def _on_mode_change(self):
        """Grey out the RAG-only inputs when running the baseline."""
        state = "normal" if self.mode_var.get() == "rag" else "disabled"
        self.topk_spin.configure(state=state)

    def _refresh_indexed(self):
        current = get_indexed_part()
        self.indexed_var.set(f"Currently indexed: {current or 'nothing'}")

    def _write(self, text, clear=False):
        self.output.configure(state="normal")
        if clear:
            self.output.delete("1.0", "end")
        self.output.insert("end", text)
        self.output.see("end")
        self.output.configure(state="disabled")

    def _set_busy(self, busy):
        self.busy = busy
        self.run_btn.configure(state="disabled" if busy else "normal")
        self.part_combo.configure(state="disabled" if busy else "readonly")
        if busy:
            self.progress.start(12)
        else:
            self.progress.stop()

    # ---- running a query
    def _run(self):
        if self.busy:
            return

        question = self.prompt_text.get("1.0", "end").strip()
        if not question:
            messagebox.showwarning("Missing question", "Please enter a question first.")
            return

        part = self.part_var.get()
        use_rag = self.mode_var.get() == "rag"

        try:
            top_k = int(self.topk_var.get())
            if top_k < 1:
                raise ValueError
        except (ValueError, tk.TclError):
            messagebox.showwarning("Invalid top_k", "top_k must be a whole number of at least 1.")
            return

        self._write("", clear=True)
        self._set_busy(True)
        threading.Thread(
            target=self._worker, args=(part, question, use_rag, top_k), daemon=True
        ).start()

    def _worker(self, part, question, use_rag, top_k):
        """Runs off the main thread. Talks to the UI only through self.msgs."""
        def say(text):
            self.msgs.put(("log", text + "\n"))

        try:
            if use_rag:
                # index first if the selected part isn't the one in the DB
                if get_indexed_part() != part:
                    self.msgs.put(("status", f"Indexing {part} (first time or switched part)..."))
                    say(f"{part} is not currently indexed, indexing it now.")
                    index_part(part, log=say)
                    self.msgs.put(("indexed", None))
                    say("")

                self.msgs.put(("status", "Retrieving and generating answer..."))
                start = time.perf_counter()
                answer, hits = query.answer_with_RAG(question, top_k=top_k)
                elapsed = time.perf_counter() - start

                retrieved = ", ".join(f"p{h['page']}({h['type']})" for h in hits)
                extra = f"Mode: RAG (top_k={top_k})\nRetrieved: {retrieved}"
                query.log_result(query.RAG_LOG_FILE, question, answer, extra, elapsed)

                say("Retrieved chunks:")
                for h in hits:
                    preview = h["content"][:120].replace("\n", " ")
                    say(f"  [Page {h['page']}, {h['type']}] {preview}")
            else:
                self.msgs.put(("status", "Generating answer (baseline)..."))
                start = time.perf_counter()
                answer = query.answer_baseline(question, partName=part.replace("_", " "))
                elapsed = time.perf_counter() - start
                query.log_result(
                    query.BASELINE_LOG_FILE, question, answer, "Mode: Baseline (no RAG)", elapsed
                )

            say("")
            say(f"Answer:\n{answer}")
            say("")
            say(f"Time: {elapsed:.2f} s")
            self.msgs.put(("done", "Done. Result saved to log file."))
        except Exception as e:
            self.msgs.put(("error", str(e)))

    def _poll(self):
        """Pull messages from the worker thread and update widgets (main thread only)."""
        try:
            while True:
                kind, payload = self.msgs.get_nowait()
                if kind == "log":
                    self._write(payload)
                elif kind == "status":
                    self.status_var.set(payload)
                elif kind == "indexed":
                    self._refresh_indexed()
                elif kind == "done":
                    self.status_var.set(payload)
                    self._set_busy(False)
                elif kind == "error":
                    self.status_var.set("Error.")
                    self._write(f"\nError: {payload}\n")
                    self._set_busy(False)
                    self._refresh_indexed()
        except queue.Empty:
            pass
        self.after(100, self._poll)


if __name__ == "__main__":
    App().mainloop()