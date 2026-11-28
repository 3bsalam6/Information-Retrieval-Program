import queue
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import pandas as pd

from reader import get_files, read_documents
from index_builder import get_spark, build_positional_index
from tfidf import build_tfidf
from searcher import search as run_search

OPERATIONS = {
    "Phrase 1 only": "PHRASE",
    "AND": "AND",
    "OR": "OR",
    "AND NOT": "AND NOT",
}


class SearchApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Positional Index Search")
        self.geometry("1000x700")

        self.selected = []
        self.docs = None
        self.paths = None
        self.index = None
        self.tfidf = None
        self.tasks = queue.Queue()

        self.recursive = tk.BooleanVar(value=True)
        self.op_var = tk.StringVar(value="Phrase 1 only")
        self.status_var = tk.StringVar(value="Ready")

        self._build_ui()
        self.after(100, self._poll_tasks)

    def _build_ui(self):
        src = ttk.LabelFrame(self, text="1) Data sources")
        src.pack(fill="x", padx=10, pady=(10, 5))

        bar = ttk.Frame(src)
        bar.pack(fill="x", padx=5, pady=5)
        ttk.Button(bar, text="Add Files...", command=self.add_files).pack(side="left", padx=2)
        ttk.Button(bar, text="Add Folder...", command=self.add_folder).pack(side="left", padx=2)
        ttk.Button(bar, text="Remove Selected", command=self.remove_selected).pack(side="left", padx=2)
        ttk.Button(bar, text="Clear", command=self.clear_files).pack(side="left", padx=2)
        ttk.Checkbutton(bar, text="Include subfolders",
                        variable=self.recursive).pack(side="left", padx=10)
        ttk.Button(bar, text="Build Index", command=self.build_index).pack(side="right", padx=2)

        list_frame = ttk.Frame(src)
        list_frame.pack(fill="x", padx=5, pady=(0, 5))
        self.file_list = tk.Listbox(list_frame, height=7, selectmode="extended")
        sb = ttk.Scrollbar(list_frame, orient="vertical", command=self.file_list.yview)
        self.file_list.configure(yscrollcommand=sb.set)
        self.file_list.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        sq = ttk.LabelFrame(self, text="2) Search")
        sq.pack(fill="x", padx=10, pady=5)

        row = ttk.Frame(sq)
        row.pack(fill="x", padx=5, pady=5)
        ttk.Label(row, text="Phrase 1:").pack(side="left")
        self.p1_entry = ttk.Entry(row, width=28)
        self.p1_entry.pack(side="left", padx=5)
        ttk.Label(row, text="Operation:").pack(side="left", padx=(10, 0))
        ttk.Combobox(row, textvariable=self.op_var, values=list(OPERATIONS),
                     state="readonly", width=14).pack(side="left", padx=5)
        ttk.Label(row, text="Phrase 2:").pack(side="left", padx=(10, 0))
        self.p2_entry = ttk.Entry(row, width=28)
        self.p2_entry.pack(side="left", padx=5)
        ttk.Button(row, text="Search", command=self.search).pack(side="left", padx=10)
        self.bind("<Return>", lambda e: self.search())

        ttk.Label(self, textvariable=self.status_var, anchor="w",
                  relief="sunken").pack(side="bottom", fill="x")

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=10, pady=5)

        results_tab = ttk.Frame(nb)
        nb.add(results_tab, text="Results")
        self.tree = ttk.Treeview(results_tab, columns=("rank", "file", "score", "path"),
                                 show="headings")
        for col, title, width in [("rank", "Rank", 60), ("file", "File", 220),
                                  ("score", "Similarity", 100), ("path", "Full path", 600)]:
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width,
                             anchor="center" if col in ("rank", "score") else "w")
        self.tree.pack(fill="both", expand=True, padx=5, pady=5)

        self.index_text = self._text_tab(nb, "Positional Index")
        self.tfidf_text = self._text_tab(nb, "TF-IDF")
        self.log_text = self._text_tab(nb, "Log")

    def _text_tab(self, nb, title):
        frame = ttk.Frame(nb)
        nb.add(frame, text=title)
        text = tk.Text(frame, wrap="none", font=("Consolas", 10), state="disabled")
        ysb = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        xsb = ttk.Scrollbar(frame, orient="horizontal", command=text.xview)
        text.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        text.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        xsb.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        return text

    @staticmethod
    def _show_text(widget, content):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", content)
        widget.configure(state="disabled")

    def add_files(self):
        names = filedialog.askopenfilenames(title="Select files")
        if names:
            self._add([Path(n) for n in names])

    def add_folder(self):
        folder = filedialog.askdirectory(title="Select folder")
        if folder:
            self._add([Path(folder)])

    def _add(self, items):
        files = get_files(items, recursive=self.recursive.get())
        self.selected = list(dict.fromkeys(self.selected + files))
        self._refresh_list()

    def remove_selected(self):
        chosen = set(self.file_list.curselection())
        self.selected = [f for i, f in enumerate(self.selected) if i not in chosen]
        self._refresh_list()

    def clear_files(self):
        self.selected = []
        self._refresh_list()

    def _refresh_list(self):
        self.file_list.delete(0, "end")
        for f in self.selected:
            self.file_list.insert("end", str(f))
        self.index = None
        self.status_var.set(f"{len(self.selected)} file(s) selected. Click Build Index.")

    def _run_in_background(self, func, on_done, busy_text):
        self.config(cursor="watch")
        self.status_var.set(busy_text)

        def worker():
            try:
                self.tasks.put((on_done, func(), None))
            except Exception as exc:
                self.tasks.put((None, None, exc))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_tasks(self):
        try:
            while True:
                callback, result, error = self.tasks.get_nowait()
                self.config(cursor="")
                if error is not None:
                    self.status_var.set("Error")
                    messagebox.showerror("Error", str(error))
                else:
                    callback(result)
        except queue.Empty:
            pass
        self.after(100, self._poll_tasks)

    def build_index(self):
        if not self.selected:
            messagebox.showwarning("No data", "Add some files or a folder first.")
            return
        files = list(self.selected)
        self._run_in_background(
            lambda: self._build_task(files),
            self._on_index_ready,
            f"Building index for {len(files)} item(s)...",
        )

    def _build_task(self, files):
        docs, paths, skipped = read_documents(files)
        if not docs:
            raise ValueError("No readable documents found in the selected files.")

        spark = get_spark()
        try:
            index = build_positional_index(spark, docs)
        finally:
            spark.stop()

        tfidf = build_tfidf(index, list(docs))
        return docs, paths, skipped, index, tfidf

    def _on_index_ready(self, result):
        self.docs, self.paths, skipped, self.index, self.tfidf = result

        self._show_text(self.index_text, self._index_report())
        self._show_text(self.tfidf_text, self._tfidf_report())

        log = [f"Indexed {len(self.docs)} document(s), {len(self.index)} unique term(s)."]
        if skipped:
            log.append(f"\nSkipped {len(skipped)} file(s):")
            log += [f"  {p}  ->  {reason}" for p, reason in skipped]
        self._show_text(self.log_text, "\n".join(log))

        self.status_var.set(f"Index ready: {len(self.docs)} document(s)")

    def _index_report(self):
        lines = ["Documents:"]
        lines += [f"  {d}: {p}" for d, p in self.paths.items()]
        lines.append("")
        for term in sorted(self.index):
            postings = "; ".join(f"{d}: {pos}" for d, pos in self.index[term].items())
            lines.append(f"{term} -> {postings}")
        return "\n".join(lines)

    def _tfidf_report(self):
        t = self.tfidf
        lengths_df = pd.DataFrame({
            "Document": t["lengths"].index,
            "Vector Length": t["lengths"].round(4).values,
        }).to_string(index=False)
        return "\n\n".join([
            "===== Raw Term Frequency (TF) =====\n" + t["raw_tf"].to_string(),
            "===== Weighted TF  [1 + log10(TF)] =====\n" + t["weighted_tf"].round(4).to_string(),
            "===== DF and IDF =====\n" +
            pd.DataFrame({"DF": t["df"], "IDF": t["idf"]}).round(4).to_string(),
            "===== TF-IDF  [Weighted TF × IDF] =====\n" + t["tfidf"].round(4).to_string(),
            "===== Document Vector Lengths =====\n" + lengths_df,
            "===== Normalized TF-IDF =====\n" + t["normalized"].round(4).to_string(),
        ])

    def search(self):
        if self.index is None:
            messagebox.showinfo("Index not built", "Add data and click Build Index first.")
            return

        op = OPERATIONS[self.op_var.get()]
        p1 = self.p1_entry.get().strip()
        p2 = self.p2_entry.get().strip()

        if not p1:
            messagebox.showwarning("Missing input", "Enter Phrase 1.")
            return
        if op != "PHRASE" and not p2:
            messagebox.showwarning("Missing input", "Enter Phrase 2 for this operation.")
            return

        results = run_search(op, p1, p2, self.index, list(self.docs), self.tfidf)

        self.tree.delete(*self.tree.get_children())
        if not results:
            self.status_var.set("No matching documents")
            return

        for rank, (doc, score) in enumerate(results, start=1):
            path = Path(self.paths[doc])
            self.tree.insert("", "end", values=(rank, path.name, f"{score:.4f}", str(path)))
        self.status_var.set(f"{len(results)} result(s)")


if __name__ == "__main__":
    SearchApp().mainloop()
