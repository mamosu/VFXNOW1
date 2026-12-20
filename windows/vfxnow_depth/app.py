"""VFXNOW Depth — Windows app: convert videos to Metavido (color + AI depth +
person stencil + metadata) for 3D software.

GUI by default; `--cli` for command-line use (see main()).
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import traceback
from pathlib import Path

VERSION = "1.0"
VIDEO_TYPES = [("Videos", "*.mp4 *.mov *.m4v *.avi *.mkv *.webm"), ("All files", "*.*")]


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def run_cli(args) -> int:
    from .convert import Converter, Settings, output_path_for

    settings = Settings(near=args.near, far=args.far, hfov=args.fov, invert=args.invert,
                        people=not args.no_people, model=args.model, crf=args.crf,
                        keep_audio=not args.no_audio)
    log = open(args.log, "a", encoding="utf-8") if args.log else sys.stdout

    def say(msg):
        print(msg, file=log, flush=True)

    converter = Converter(settings, status=say)
    out_dir = Path(args.output) if args.output else None
    for f in args.inputs:
        src = Path(f)
        dst = output_path_for(src, out_dir)
        converter.convert(src, dst, lambda p, img, msg: None)
        say(f"OK {dst}")
    return 0


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

def run_gui() -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from PIL import Image, ImageTk

    from .convert import Converter, Settings, output_path_for
    from .depth import MODELS

    root = tk.Tk()
    root.title(f"VFXNOW Depth {VERSION}")
    # Fit and center on the screen (leave room for the taskbar)
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    w, h = min(1000, sw - 40), min(640, sh - 100)
    root.geometry(f"{w}x{h}+{(sw - w) // 2}+{max((sh - h) // 2 - 30, 0)}")
    root.minsize(min(900, w), min(500, h))

    BG, PANEL, FG, ACCENT = "#151515", "#232323", "#eeeeee", "#0085ff"
    root.configure(bg=BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=BG, foreground=FG, fieldbackground=PANEL)
    style.configure("TLabel", background=BG, foreground=FG)
    style.configure("Dim.TLabel", foreground="#9a9a9a")
    style.configure("TCheckbutton", background=BG, foreground=FG)
    style.configure("TButton", background=PANEL, foreground=FG, borderwidth=0, padding=6)
    style.map("TButton", background=[("active", "#333333")])
    style.configure("Accent.TButton", background=ACCENT, foreground="white")
    style.map("Accent.TButton", background=[("active", "#2a99ff"), ("disabled", "#2b4560")])
    style.configure("Horizontal.TProgressbar", troughcolor=PANEL, background=ACCENT,
                    bordercolor=PANEL, lightcolor=ACCENT, darkcolor=ACCENT)
    style.configure("Horizontal.TScale", troughcolor=PANEL, background=ACCENT,
                    bordercolor=BG, lightcolor=ACCENT, darkcolor=ACCENT)
    style.map("Horizontal.TScale", background=[("active", "#2a99ff")])
    style.configure("TRadiobutton", background=BG, foreground=FG)
    style.map("TCheckbutton", background=[("active", BG)])
    style.map("TRadiobutton", background=[("active", BG)])

    files: list[Path] = []
    events: "queue.Queue[tuple]" = queue.Queue()
    cancel = threading.Event()
    state = {"busy": False, "photo": None}

    # --- layout -------------------------------------------------------------
    left = ttk.Frame(root, padding=14)
    left.pack(side="left", fill="both", expand=True)
    right = ttk.Frame(root, padding=14)
    right.pack(side="right", fill="y")

    # File buttons at the top so they're always visible
    btns = ttk.Frame(left)
    btns.pack(side="top", fill="x", pady=(0, 10))

    preview_box = tk.Frame(left, bg=PANEL, width=560, height=300)
    preview_box.pack(fill="both", expand=True)
    preview_box.pack_propagate(False)
    preview = tk.Label(preview_box, bg=PANEL, fg="#9a9a9a",
                       text="Add videos, then click Convert.\nA live preview appears here.")
    preview.pack(fill="both", expand=True)

    status = ttk.Label(left, text="", style="Dim.TLabel")
    status.pack(anchor="w", pady=(10, 4))
    progress = ttk.Progressbar(left, mode="determinate", maximum=1.0)
    progress.pack(fill="x")
    overall = ttk.Label(left, text="", style="Dim.TLabel")
    overall.pack(anchor="w", pady=(4, 8))

    list_frame = ttk.Frame(left)
    list_frame.pack(fill="x")
    listbox = tk.Listbox(list_frame, bg=PANEL, fg=FG, selectbackground=ACCENT,
                         borderwidth=0, highlightthickness=0, height=4)
    listbox.pack(side="left", fill="both", expand=True)

    def add_files():
        for f in filedialog.askopenfilenames(title="Choose videos", filetypes=VIDEO_TYPES):
            p = Path(f)
            if p not in files:
                files.append(p)
                listbox.insert("end", p.name)
        refresh()

    def remove_selected():
        for i in reversed(listbox.curselection()):
            listbox.delete(i)
            files.pop(i)
        refresh()

    add_btn = ttk.Button(btns, text="+ Add videos…", style="Accent.TButton", command=add_files)
    add_btn.pack(side="left")
    rm_btn = ttk.Button(btns, text="Remove", command=remove_selected)
    rm_btn.pack(side="left", padx=6)

    # --- settings -----------------------------------------------------------
    near = tk.DoubleVar(value=0.3)
    far = tk.DoubleVar(value=6.0)
    fov = tk.DoubleVar(value=65.0)
    invert = tk.BooleanVar(value=False)
    people = tk.BooleanVar(value=True)
    audio = tk.BooleanVar(value=True)
    model = tk.StringVar(value="small")
    out_dir = tk.StringVar(value="")

    def slider(label, var, lo, hi, fmt):
        ttk.Label(right, text=label).pack(anchor="w")
        row = ttk.Frame(right)
        row.pack(fill="x", pady=(0, 8))
        val = ttk.Label(row, width=8, style="Dim.TLabel")
        val.pack(side="right")
        s = ttk.Scale(row, from_=lo, to=hi, variable=var, length=220,
                      command=lambda _=None: val.config(text=fmt.format(var.get())))
        s.pack(side="left", fill="x", expand=True)
        val.config(text=fmt.format(var.get()))
        return s

    ttk.Label(right, text="Settings", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 8))
    controls = [
        slider("Near (meters)", near, 0.05, 3.0, "{:.2f} m"),
        slider("Far (meters)", far, 1.0, 30.0, "{:.1f} m"),
        slider("Field of view (horizontal)", fov, 20, 120, "{:.0f}°"),
    ]
    for text, var in (("Person cutout (stencil)", people),
                      ("Invert depth (if near/far look swapped)", invert),
                      ("Keep audio", audio)):
        c = ttk.Checkbutton(right, text=text, variable=var)
        c.pack(anchor="w", pady=2)
        controls.append(c)

    ttk.Label(right, text="Depth model").pack(anchor="w", pady=(10, 0))
    for key, label in (("small", "Small — fast (Apache-2.0)"),
                       ("base", "Base — sharper, slower, ~400 MB download\n(non-commercial license)")):
        r = ttk.Radiobutton(right, text=label, value=key, variable=model)
        r.pack(anchor="w")
        controls.append(r)

    ttk.Label(right, text="Save to").pack(anchor="w", pady=(10, 0))
    out_label = ttk.Label(right, text="Same folder as each video", style="Dim.TLabel",
                          wraplength=260)
    out_label.pack(anchor="w")

    def choose_out():
        d = filedialog.askdirectory(title="Output folder")
        if d:
            out_dir.set(d)
            out_label.config(text=d)

    out_btn = ttk.Button(right, text="Choose folder…", command=choose_out)
    out_btn.pack(anchor="w", pady=(4, 14))
    controls += [out_btn, add_btn, rm_btn]

    go_btn = ttk.Button(right, text="Convert", style="Accent.TButton")
    go_btn.pack(fill="x", pady=(6, 0))

    ttk.Label(right, text="Output: <name>_metavido.mp4 (1920×1080, H.264)\n"
                          "Depth is AI-estimated and relative: Near/Far set the scale.\n"
                          "Camera is treated as fixed.",
              style="Dim.TLabel", justify="left").pack(anchor="w", pady=(12, 0))

    def refresh():
        busy = state["busy"]
        for c in controls:
            c.state(["disabled"] if busy else ["!disabled"])
        go_btn.config(text="Cancel" if busy else "Convert")
        go_btn.state(["!disabled"] if (busy or files) else ["disabled"])
        if not busy:
            overall.config(text=f"{len(files)} video(s) queued" if files else "")

    # --- worker -------------------------------------------------------------
    def worker(settings, items, dest):
        try:
            conv = Converter(settings, status=lambda m: events.put(("status", m)))
            for n, src in enumerate(items, 1):
                if cancel.is_set():
                    break
                events.put(("overall", f"Video {n} of {len(items)}"))
                dst = output_path_for(src, dest)
                conv.convert(src, dst,
                             lambda p, img, msg: events.put(("progress", p, img, msg)), cancel)
            events.put(("done", None))
        except InterruptedError:
            events.put(("done", "Cancelled"))
        except Exception as e:
            traceback.print_exc()
            events.put(("error", str(e)))

    def start():
        if state["busy"]:
            cancel.set()
            status.config(text="Cancelling…")
            return
        if not files:
            return
        if model.get() == "base" and not messagebox.askokcancel(
                "Base model", f"The Base model's license is {MODELS['base'][2]}.\n"
                              "Use Small for commercial projects. Continue?"):
            return
        settings = Settings(near=near.get(), far=far.get(), hfov=fov.get(),
                            invert=invert.get(), people=people.get(), model=model.get(),
                            keep_audio=audio.get())
        cancel.clear()
        state["busy"] = True
        refresh()
        dest = Path(out_dir.get()) if out_dir.get() else None
        threading.Thread(target=worker, args=(settings, list(files), dest), daemon=True).start()

    go_btn.config(command=start)

    def poll():
        try:
            while True:
                ev = events.get_nowait()
                kind = ev[0]
                if kind == "status":
                    status.config(text=ev[1])
                elif kind == "overall":
                    overall.config(text=ev[1])
                elif kind == "progress":
                    _, p, img, msg = ev
                    progress["value"] = p
                    status.config(text=msg)
                    if img is not None:
                        w = max(preview_box.winfo_width(), 160)
                        h = max(preview_box.winfo_height(), 90)
                        scale = min(w / 16, h / 9)
                        size = (int(16 * scale), int(9 * scale))
                        photo = ImageTk.PhotoImage(Image.fromarray(img).resize(size))
                        state["photo"] = photo
                        preview.config(image=photo, text="")
                elif kind == "done":
                    state["busy"] = False
                    status.config(text=ev[1] or "All done ✓ — files saved")
                    progress["value"] = 0 if ev[1] else 1.0
                    refresh()
                elif kind == "error":
                    state["busy"] = False
                    refresh()
                    status.config(text="Error")
                    messagebox.showerror("Conversion failed", ev[1])
        except queue.Empty:
            pass
        root.after(80, poll)

    refresh()
    poll()
    root.mainloop()
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="VFXNOW Depth")
    parser.add_argument("--cli", action="store_true", help="run without the window")
    parser.add_argument("inputs", nargs="*", help="video files (CLI mode)")
    parser.add_argument("-o", "--output", help="output folder (default: next to each video)")
    parser.add_argument("--near", type=float, default=0.3)
    parser.add_argument("--far", type=float, default=6.0)
    parser.add_argument("--fov", type=float, default=65.0, help="horizontal FOV, degrees")
    parser.add_argument("--invert", action="store_true")
    parser.add_argument("--no-people", action="store_true")
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--model", choices=["small", "base"], default="small")
    parser.add_argument("--crf", type=int, default=12)
    parser.add_argument("--log", help="write CLI messages to this file")
    parser.add_argument("--version", action="store_true")
    args = parser.parse_args(argv)

    if args.version:
        msg = f"VFXNOW Depth {VERSION}"
        if args.log:
            Path(args.log).write_text(msg + "\n", encoding="utf-8")
        else:
            print(msg)
        return 0
    if args.cli:
        if not args.inputs:
            parser.error("--cli needs at least one input video")
        try:
            return run_cli(args)
        except Exception:
            if args.log:
                with open(args.log, "a", encoding="utf-8") as f:
                    traceback.print_exc(file=f)
            raise
    return run_gui()


if __name__ == "__main__":
    sys.exit(main())
