#!/usr/bin/env python3
"""根の長さ 自動計測ツール (デスクトップ版)

画像を追加すると、1 枚ずつ自動で
  水槽の位置を見つける → 緑テープの 10 cm の印を測る → 左右それぞれ最も長い根を測る
を行い、結果を一覧に表示します。計測の中身は root_length.py と同じです。

起動: start_root_tool.bat をダブルクリック (または python root_tool.py)
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import queue
import threading
import sys
import traceback
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageDraw, ImageFont, ImageTk

import root_length as rl

APP_NAME = "根の長さ 自動計測"
APP_DIR = Path(__file__).resolve().parent
LAST_SETTINGS = APP_DIR / "root_last_settings.json"
IMAGE_TYPES = [("画像", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.JPG *.JPEG *.PNG *.TIF *.TIFF *.BMP"),
               ("すべて", "*.*")]
SIDE_COLORS = {"左": "#3cff6e", "右": "#3cff6e"}
ROI_COLOR = "#ffd84d"
MARK_COLOR = "#4de6ff"
CAND_COLOR = "#ff8a3d"

# 計測条件: (キー, 見出し, 既定値, 単位・説明)
NUM_FIELDS = [
    ("mark_mm", "目印の長さ", 100.0, "mm (青テープの上端〜下端)", False),
    ("min_mm", "最短の根", 3.0, "mm より短いものは無視", False),
    ("top_pct", "根元の位置", 20.0, "% (範囲の上から)", False),
    ("background", "背景ムラ除去", 15.0, "px (0 で無効)", True),
    ("blob_pct", "太い塊の除去", 0.4, "% (スポンジ等。0 で無効)", True),
    ("blur", "ぼかし", 1.0, "(ノイズが多いとき大きく)", True),
    ("min_size", "ゴミの除去", 80.0, "px より小さい塊を消す", True),
]
DEFAULTS = {k: v for k, _, v, _, _ in NUM_FIELDS}
DEFAULTS.update(threshold="自動 (大津)", invert=False, output_dir="", output_csv=True,
                output_overlay=True, copy_header=True, last_dir="")


def fmt(v, nd=1):
    return "" if v in ("", None) else f"{v:.{nd}f}"


def load_font(size):
    for name in ("meiryo.ttc", "YuGothM.ttc", "msgothic.ttc", "NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size), name != "DejaVuSans.ttf"
        except OSError:
            continue
    return ImageFont.load_default(), False


class App:
    def __init__(self, root):
        self.root = root
        root.title(APP_NAME)
        self.files: list[Path] = []
        self.items: dict[Path, dict] = {}   # パス → {"status", "data", "error", "roi"}
        self.cur: Path | None = None        # 表示中の画像
        self.img: Image.Image | None = None
        self.photo = None
        self.scale = 1.0
        self.zoom = 1.0
        self.center = None
        self.ox = self.oy = 0.0
        self.pan = None
        self.drag = None
        self._after = {}
        self.last_dir = ""
        self.q = queue.Queue()              # ワーカー → 画面
        self.jobs = queue.Queue()           # 画面 → ワーカー
        self.gen = 0                        # 中止したら増やす (古い仕事は捨てる)
        self.n_total = self.n_done = 0
        self.saving = False
        self.fixed_roi = None               # 「全画像に使う」で決めた測定範囲
        self.roi_vars = [tk.StringVar() for _ in range(4)]
        self.base_mem = {}                  # 記憶した根元 {"左": [fx, fy], ...} (測定範囲に対する割合)
        self.mem_label = tk.StringVar()
        self.crop = None                    # 切り抜く範囲 [左, 上, 幅, 高さ] (元の画像に対する割合。全画像共通)
        self.crop_mode = False              # 切り抜く範囲を選んでいる最中
        self.crop_sel = None                # 選んでいる範囲 (この画像の px)
        self.crop_label = tk.StringVar()
        self.snap_mode = False              # なぞって補正の最中
        self.stroke = None                  # なぞっている線 (画像の座標 (y, x) の列)
        self.hdrag = None                   # 補正線の点を動かしている最中

        self.vars = {k: tk.StringVar(value=f"{v:g}") for k, v in DEFAULTS.items() if isinstance(v, float)}
        self.threshold = tk.StringVar(value=DEFAULTS["threshold"])
        self.invert = tk.BooleanVar(value=False)
        self.target = tk.StringVar(value="root")   # 測るもの: root=根 / leaf=葉（地上部）
        self.out_dir = tk.StringVar()
        self.out_csv = tk.BooleanVar(value=True)
        self.out_overlay = tk.BooleanVar(value=True)
        self.copy_header = tk.BooleanVar(value=True)
        self.show_cands = tk.BooleanVar(value=True)
        self.preset_label = tk.StringVar(value="(なし)")
        self.zoom_label = tk.StringVar()
        self.pixel_info = tk.StringVar()
        self.status = tk.StringVar(value="「ファイルを追加…」か「フォルダごと追加…」で画像を選ぶと、自動で計測します")
        self.res_left = tk.StringVar(value="左: —")
        self.res_right = tk.StringVar(value="右: —")
        self.res_scale = tk.StringVar(value="")
        self.res_roi = tk.StringVar(value="")
        self.res_note = tk.StringVar(value="")

        self._build()
        self.show_mem()
        self.show_crop()
        if LAST_SETTINGS.exists():
            try:
                self.apply_settings(json.loads(LAST_SETTINGS.read_text(encoding="utf-8")))
                self.preset_label.set("前回の設定")
            except Exception:
                pass
        threading.Thread(target=self._worker, daemon=True).start()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(100, self.poll_queue)

    # ---------- 画面の組み立て ----------
    def _build(self):
        root = self.root
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)
        pad = dict(padx=6, pady=4)

        # 左: 画像一覧 (結果つき)
        left = ttk.LabelFrame(root, text="画像ファイル")
        left.grid(row=0, column=0, sticky="nsew", **pad)
        left.rowconfigure(0, weight=1)
        cols = ("left", "right", "state")
        self.tree = ttk.Treeview(left, columns=cols, selectmode="extended", height=20)
        self.tree.heading("#0", text="画像")
        self.tree.heading("left", text="左 mm")
        self.tree.heading("right", text="右 mm")
        self.tree.heading("state", text="状態")
        self.tree.column("#0", width=170, stretch=True)
        for c, w in (("left", 62), ("right", 62), ("state", 70)):
            self.tree.column(c, width=w, anchor="e" if c != "state" else "center", stretch=False)
        self.tree.grid(row=0, column=0, columnspan=2, sticky="nsew")
        sb = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        sb.grid(row=0, column=2, sticky="ns")
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.preview_selected())
        self.tree.tag_configure("ng", foreground="#c03020")
        ttk.Button(left, text="ファイルを追加…", command=self.add_files).grid(row=1, column=0, sticky="ew")
        ttk.Button(left, text="フォルダごと追加…", command=self.add_folder).grid(row=1, column=1, sticky="ew")
        ttk.Button(left, text="選択を削除", command=self.remove_files).grid(row=2, column=0, sticky="ew")
        ttk.Button(left, text="全てクリア", command=self.clear_files).grid(row=2, column=1, sticky="ew")
        ttk.Label(left, text="追加すると自動で計測します (なぞる作業は不要)",
                  foreground="#555").grid(row=3, column=0, columnspan=3, sticky="w")

        # 中央: プレビュー
        mid = ttk.Frame(root)
        mid.grid(row=0, column=1, sticky="nsew", **pad)
        mid.columnconfigure(0, weight=1)
        mid.rowconfigure(1, weight=1)
        tb = ttk.Frame(mid)
        tb.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 2))
        self.btn_snap_tb = ttk.Button(tb, text="✎ なぞって補正", width=14, command=self.toggle_snap)
        self.btn_snap_tb.pack(side="left", padx=(0, 4))
        self.btn_crop_tb = ttk.Button(tb, text="✂ 切り抜き", width=10, command=self.toggle_crop)
        self.btn_crop_tb.pack(side="left", padx=(0, 6))
        ttk.Button(tb, text="全体表示", width=8, command=self.zoom_fit).pack(side="left")
        ttk.Button(tb, text="100%", width=6, command=self.zoom_100).pack(side="left", padx=2)
        ttk.Button(tb, text="＋", width=3, command=lambda: self.zoom_by(1.5)).pack(side="left")
        ttk.Button(tb, text="−", width=3, command=lambda: self.zoom_by(1 / 1.5)).pack(side="left", padx=2)
        ttk.Label(tb, textvariable=self.zoom_label, width=7).pack(side="left", padx=4)
        ttk.Checkbutton(tb, text="候補の線も表示", variable=self.show_cands,
                        command=self.draw_overlay).pack(side="left", padx=4)
        ttk.Label(tb, text="ホイール: 拡大・縮小 / 右ドラッグ: 移動",
                  foreground="#555").pack(side="left", padx=8)

        self.canvas = tk.Canvas(mid, width=820, height=620, bg="#202020", highlightthickness=0,
                                cursor="crosshair")
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.vbar = ttk.Scrollbar(mid, orient="vertical", command=lambda *a: self._scroll("y", *a))
        self.vbar.grid(row=1, column=1, sticky="ns")
        self.hbar = ttk.Scrollbar(mid, orient="horizontal", command=lambda *a: self._scroll("x", *a))
        self.hbar.grid(row=2, column=0, sticky="ew")
        c = self.canvas
        c.bind("<ButtonPress-1>", self.on_press)
        c.bind("<B1-Motion>", self.on_motion)
        c.bind("<ButtonRelease-1>", self.on_release)
        c.bind("<Double-Button-1>", self.on_double)
        for b in ("2", "3"):
            c.bind(f"<ButtonPress-{b}>", self.on_pan_start)
            c.bind(f"<B{b}-Motion>", self.on_pan)
            c.bind(f"<ButtonRelease-{b}>", self.on_pan_end)
        c.bind("<MouseWheel>", lambda e: self.zoom_by(1.25 if e.delta > 0 else 1 / 1.25, e.x, e.y))
        c.bind("<Button-4>", lambda e: self.zoom_by(1.25, e.x, e.y))          # Linux
        c.bind("<Button-5>", lambda e: self.zoom_by(1 / 1.25, e.x, e.y))
        c.bind("<Motion>", self.on_hover)
        c.bind("<Leave>", lambda e: self.pixel_info.set(""))
        c.bind("<Configure>", lambda e: self._debounce("redraw", 80, self.show_image))
        ttk.Label(mid, textvariable=self.pixel_info, foreground="#333").grid(row=3, column=0, columnspan=2, sticky="w")
        ttk.Label(mid, text="緑 = 測った根  橙 = 他の候補  赤点線 = 除外した線  黄 = 測定範囲 (点線で左右を分ける)  "
                            "水色 = 10 cm の印  白い点線の円 = 記憶した根元\n"
                            "線をクリック: 緑なら除外 / 橙なら採用    黄色の枠: 辺をドラッグで伸縮、内側をドラッグで移動、"
                            "外側をドラッグで新しく囲む",
                  foreground="#555").grid(row=4, column=0, columnspan=2, sticky="w")

        # 右: 結果と設定
        right = ttk.Frame(root)
        right.grid(row=0, column=2, sticky="ns", **pad)

        tf = ttk.Frame(right)
        tf.pack(fill="x", pady=(0, 6))
        ttk.Label(tf, text="測るもの:", font=("", 11, "bold")).pack(side="left", padx=(2, 6))
        for val, txt in (("root", "根（水中）"), ("leaf", "葉（地上部）")):
            ttk.Radiobutton(tf, text=txt, value=val, variable=self.target,
                            command=self.on_target).pack(side="left", padx=4)

        rf = ttk.LabelFrame(right, text="この画像の結果")
        rf.pack(fill="x", pady=(0, 6))
        big = ("", 15, "bold")
        ttk.Label(rf, textvariable=self.res_left, font=big).grid(row=0, column=0, sticky="w", padx=4)
        ttk.Label(rf, textvariable=self.res_right, font=big).grid(row=0, column=1, sticky="w", padx=12)
        ttk.Label(rf, textvariable=self.res_scale).grid(row=1, column=0, columnspan=2, sticky="w", padx=4)
        ttk.Label(rf, textvariable=self.res_roi).grid(row=2, column=0, columnspan=2, sticky="w", padx=4)
        ttk.Label(rf, textvariable=self.res_note, foreground="#c03020", wraplength=330).grid(
            row=3, column=0, columnspan=2, sticky="w", padx=4)
        ef = ttk.Frame(rf)
        ef.grid(row=4, column=0, columnspan=2, sticky="w", padx=4, pady=(4, 0))
        for j, t in enumerate(("X", "Y", "幅", "高さ")):
            ttk.Label(ef, text=t).grid(row=0, column=2 * j, padx=(4 if j else 0, 1))
            sp = ttk.Spinbox(ef, from_=0, to=100000, increment=5, width=6, textvariable=self.roi_vars[j])
            sp.grid(row=0, column=2 * j + 1)
            sp.bind("<Return>", lambda e: self.apply_typed_roi())
        bf = ttk.Frame(rf)
        bf.grid(row=5, column=0, columnspan=2, sticky="ew", padx=4, pady=(2, 4))
        ttk.Button(bf, text="この数値で再計測", command=self.apply_typed_roi).pack(side="left")
        ttk.Button(bf, text="全画像に使う", command=self.roi_to_all).pack(side="left", padx=2)
        self.btn_auto_roi = ttk.Button(bf, text="自動に戻す", command=self.reset_roi, state="disabled")
        self.btn_auto_roi.pack(side="left")
        self.btn_undo_pick = ttk.Button(rf, text="根の選び直しを取り消す", command=self.reset_choice, state="disabled")
        self.btn_undo_pick.grid(row=6, column=0, columnspan=2, sticky="w", padx=4, pady=(0, 2))
        mf = ttk.Frame(rf)
        mf.grid(row=7, column=0, columnspan=2, sticky="w", padx=4, pady=(2, 0))
        ttk.Button(mf, text="根元の位置を記憶", command=self.remember_bases).pack(side="left")
        ttk.Button(mf, text="記憶を消す", command=self.forget_bases).pack(side="left", padx=2)
        ttk.Label(rf, textvariable=self.mem_label, foreground="#555", wraplength=360).grid(
            row=8, column=0, columnspan=2, sticky="w", padx=4, pady=(0, 4))

        cf = ttk.LabelFrame(right, text="切り抜き (トリミング)")
        cf.pack(fill="x", pady=(0, 6))
        cb = ttk.Frame(cf)
        cb.pack(fill="x", padx=4, pady=(2, 0))
        self.btn_crop = ttk.Button(cb, text="切り抜く範囲を選ぶ", command=self.toggle_crop)
        self.btn_crop.pack(side="left")
        self.btn_crop_apply = ttk.Button(cb, text="全画像をこの範囲で切り抜く", command=self.apply_crop, state="disabled")
        self.btn_crop_apply.pack(side="left", padx=2)
        self.btn_crop_one = ttk.Button(cb, text="この画像だけ", command=self.apply_crop_one, state="disabled")
        self.btn_crop_one.pack(side="left", padx=2)
        ttk.Button(cb, text="解除", command=self.clear_crop).pack(side="left")
        ttk.Label(cf, textvariable=self.crop_label, foreground="#555", wraplength=360).pack(
            fill="x", padx=4, pady=(2, 4))

        pf = ttk.LabelFrame(right, text="設定ファイル (計測条件の保存/読込)")
        ttk.Button(pf, text="設定を保存…", command=self.save_preset).grid(row=0, column=0, sticky="ew", padx=2)
        ttk.Button(pf, text="設定を読込…", command=self.load_preset).grid(row=0, column=1, sticky="ew", padx=2)
        ttk.Label(pf, text="読込中:").grid(row=1, column=0, sticky="e")
        ttk.Label(pf, textvariable=self.preset_label, wraplength=220).grid(row=1, column=1, sticky="w")
        ttk.Label(pf, text="前回使った設定は起動時に自動で読み込まれます",
                  foreground="#555").grid(row=2, column=0, columnspan=2, sticky="w")

        cf = ttk.LabelFrame(right, text="計測条件 (変えたら「再計測」)")
        self.adv = ttk.Frame(cf)        # 詳細な条件 (ふだんは隠す)
        r = ra = 0
        for key, label, _, unit, adv in NUM_FIELDS:
            parent, row = (self.adv, ra) if adv else (cf, r)
            ttk.Label(parent, text=label, width=10, anchor="e").grid(row=row, column=0, sticky="e")
            ttk.Spinbox(parent, from_=0, to=100000, increment=1 if key != "blob_pct" else 0.1, width=7,
                        textvariable=self.vars[key]).grid(row=row, column=1, sticky="w")
            ttk.Label(parent, text=unit, foreground="#555").grid(row=row, column=2, columnspan=2, sticky="w")
            if adv:
                ra += 1
            else:
                r += 1
        ttk.Label(self.adv, text="しきい値", width=10, anchor="e").grid(row=ra, column=0, sticky="e")
        ttk.Combobox(self.adv, textvariable=self.threshold, values=["自動 (大津)", "20", "30", "40", "60"],
                     width=10).grid(row=ra, column=1, columnspan=2, sticky="w")
        ttk.Label(self.adv, text="0〜255", foreground="#555").grid(row=ra, column=3, sticky="w")
        ttk.Checkbutton(self.adv, text="白い背景に黒い根 (明暗反転)", variable=self.invert).grid(
            row=ra + 1, column=1, columnspan=3, sticky="w")
        ttk.Button(self.adv, text="既定値に戻す", command=self.reset_conditions).grid(
            row=ra + 2, column=1, columnspan=3, sticky="w", pady=2)
        self.show_adv = tk.BooleanVar(value=False)
        ttk.Checkbutton(cf, text="詳細な条件を表示 (うまく測れないとき)", variable=self.show_adv,
                        command=lambda: self.adv.grid() if self.show_adv.get() else self.adv.grid_remove()).grid(
            row=r, column=0, columnspan=4, sticky="w")
        self.adv.grid(row=r + 1, column=0, columnspan=4, sticky="w")
        self.adv.grid_remove()
        r += 2
        ttk.Label(cf, text="出力先").grid(row=r, column=0, sticky="e")
        ttk.Entry(cf, textvariable=self.out_dir, width=22).grid(row=r, column=1, columnspan=2, sticky="ew")
        ttk.Button(cf, text="参照…", command=self.choose_out_dir).grid(row=r, column=3, sticky="w")
        r += 1
        ttk.Label(cf, text="空欄 = 画像と同じフォルダ", foreground="#555").grid(row=r, column=1, columnspan=3, sticky="w")
        r += 1
        ttk.Label(cf, text="出力形式").grid(row=r, column=0, sticky="e")
        ttk.Checkbutton(cf, text="結果CSV", variable=self.out_csv).grid(row=r, column=1, columnspan=1, sticky="w")
        ttk.Checkbutton(cf, text="確認画像 (_check.png)", variable=self.out_overlay).grid(
            row=r, column=2, columnspan=2, sticky="w")

        rn = ttk.LabelFrame(right, text="計測・結果の取り出し")
        for f in (rn, cf, pf):   # 大事なボタンが画面の下に隠れないよう、計測を上に置く
            f.pack(fill="x", pady=(0, 6))
        self.btn_sel = ttk.Button(rn, text="選択した画像を再計測", command=lambda: self.run(False))
        self.btn_sel.pack(fill="x", padx=4, pady=2)
        self.btn_all = ttk.Button(rn, text="リストの全画像を再計測 (一括)", command=lambda: self.run(True))
        self.btn_all.pack(fill="x", padx=4, pady=2)
        self.btn_cancel = ttk.Button(rn, text="中止", command=self.cancel, state="disabled")
        self.btn_cancel.pack(fill="x", padx=4, pady=2)
        self.pbar = ttk.Progressbar(rn, maximum=1.0)
        self.pbar.pack(fill="x", padx=4, pady=4)
        ttk.Label(rn, textvariable=self.status, wraplength=330).pack(fill="x", padx=4, pady=(0, 4))
        self.btn_save = ttk.Button(rn, text="結果を保存 (CSV・確認画像)", command=self.save_results)
        self.btn_save.pack(fill="x", padx=4, pady=2)
        kf = ttk.Frame(rn)
        kf.pack(fill="x", padx=4, pady=(0, 4))
        ttk.Button(kf, text="Excel用にコピー", command=self.copy_results).pack(side="left", expand=True, fill="x")
        ttk.Checkbutton(kf, text="見出しも含める", variable=self.copy_header).pack(side="left", padx=4)

    def _debounce(self, key, ms, fn):
        if key in self._after:
            self.root.after_cancel(self._after[key])
        self._after[key] = self.root.after(ms, fn)

    # ---------- 設定 ----------
    def conditions(self) -> dict:
        """画面の計測条件を読む。数値でなければ ValueError。"""
        s = {k: float(self.vars[k].get()) for k in self.vars}
        t = self.threshold.get().strip()
        if not t or t.startswith("自動") or t.lower() == "otsu":
            t = "otsu"
        else:
            float(t)
        s.update(threshold=t, invert=self.invert.get())
        return s

    def crop_of(self, it):
        """その画像に使う切り抜き: 画像ごとの切り抜きがあればそれ、なければ全画像共通のもの。"""
        c = it.get("crop") or self.crop
        return tuple(c) if c else None

    def make_args(self, s, roi="auto", crop=None):
        return rl.make_args(
            mark_mm=s["mark_mm"], min_mm=s["min_mm"], top_band=s["top_pct"] / 100,
            background=int(s["background"]), blob=s["blob_pct"] / 100, blur=s["blur"],
            min_size=int(s["min_size"]), threshold=s["threshold"], invert=s["invert"], roi=roi,
            crop=crop, target=self.target.get())

    def collect_settings(self):
        s = self.conditions()
        return {"tool": APP_NAME, "version": 1, **s,
                "output_dir": self.out_dir.get().strip(), "output_csv": self.out_csv.get(),
                "output_overlay": self.out_overlay.get(), "copy_header": self.copy_header.get(),
                "last_dir": self.last_dir, "base_memory": self.base_mem, "crop": self.crop,
                "target": self.target.get()}

    def apply_settings(self, s):
        for k, var in self.vars.items():
            var.set(f"{float(s.get(k, DEFAULTS[k])):g}")
        t = s.get("threshold", "otsu")
        self.threshold.set(DEFAULTS["threshold"] if t == "otsu" else str(t))
        self.invert.set(bool(s.get("invert", False)))
        self.out_dir.set(s.get("output_dir", ""))
        self.out_csv.set(s.get("output_csv", True))
        self.out_overlay.set(s.get("output_overlay", True))
        self.copy_header.set(s.get("copy_header", True))
        self.base_mem = {k: list(v) for k, v in (s.get("base_memory") or {}).items() if k in ("左", "右")}
        self.target.set("leaf" if s.get("target") == "leaf" else "root")
        c = s.get("crop")
        self.crop = [float(v) for v in c] if c and len(c) == 4 else None
        if hasattr(self, "mem_label"):
            self.show_mem()
            self.show_crop()
        if s.get("last_dir") and Path(s["last_dir"]).is_dir():
            self.last_dir = s["last_dir"]

    def reset_conditions(self):
        keep = {"output_dir": self.out_dir.get(), "output_csv": self.out_csv.get(),
                "output_overlay": self.out_overlay.get(), "copy_header": self.copy_header.get(),
                "last_dir": self.last_dir, "base_memory": self.base_mem, "crop": self.crop,
                "target": self.target.get()}
        self.apply_settings({**DEFAULTS, **keep, "threshold": "otsu"})

    def save_last(self):
        try:
            LAST_SETTINGS.write_text(json.dumps(self.collect_settings(), ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        except Exception:
            pass

    def save_preset(self):
        try:
            s = self.collect_settings()
        except ValueError:
            messagebox.showerror(APP_NAME, "計測条件には数値を入力してください")
            return
        p = filedialog.asksaveasfilename(title="設定を保存", defaultextension=".json",
                                         filetypes=[("設定ファイル", "*.json")])
        if p:
            Path(p).write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
            self.preset_label.set(Path(p).name)

    def load_preset(self):
        p = filedialog.askopenfilename(title="設定を読込", filetypes=[("設定ファイル", "*.json")])
        if not p:
            return
        try:
            self.apply_settings(json.loads(Path(p).read_text(encoding="utf-8")))
            self.preset_label.set(Path(p).name)
            if self.files and messagebox.askyesno(APP_NAME, "読み込んだ条件で全画像を再計測しますか?"):
                self.run(True)
        except Exception as e:
            messagebox.showerror(APP_NAME, f"設定ファイルを読み込めません:\n{e}")

    def choose_out_dir(self):
        d = filedialog.askdirectory(title="結果の出力先フォルダ")
        if d:
            self.out_dir.set(d)

    # ---------- ファイル ----------
    def add_files(self):
        paths = filedialog.askopenfilenames(title="画像を選択", initialdir=self.last_dir or None,
                                            filetypes=IMAGE_TYPES)
        if paths:
            self.last_dir = str(Path(paths[0]).parent)
            self._add_paths([Path(p) for p in paths])

    def add_folder(self):
        d = filedialog.askdirectory(title="画像が入っているフォルダを選択", initialdir=self.last_dir or None)
        if not d:
            return
        self.last_dir = d
        paths = sorted(p for p in Path(d).iterdir() if p.is_file() and p.suffix.lower() in rl.IMAGE_EXTS)
        if not paths:
            messagebox.showinfo(APP_NAME, "このフォルダには画像がありません")
            return
        self._add_paths(paths)

    def _add_paths(self, paths):
        new = [p for p in paths if p not in self.items]
        for p in new:
            self.files.append(p)
            self.items[p] = {"status": "待ち", "data": None, "error": None, "roi": self.fixed_roi,
                             "force": {}, "excl": set(), "crop": None, "snap": {}}
            self.tree.insert("", "end", iid=str(p), text=p.name, values=("", "", "待ち"))
        if new and self.cur is None:
            self.tree.selection_set(str(new[0]))
            self.tree.see(str(new[0]))
        self.enqueue(new)

    def remove_files(self):
        for iid in self.tree.selection():
            p = Path(iid)
            self.tree.delete(iid)
            self.files.remove(p)
            self.items.pop(p, None)
            if p == self.cur:
                self.cur, self.img = None, None
                self.canvas.delete("all")
                self.show_result()

    def clear_files(self):
        self.cancel()
        self.tree.delete(*self.tree.get_children())
        self.files.clear()
        self.items.clear()
        self.cur, self.img = None, None
        self.canvas.delete("all")
        self.show_result()

    def selected_files(self):
        return [Path(i) for i in self.tree.selection()]

    # ---------- 計測 (裏で 1 枚ずつ) ----------
    def enqueue(self, paths):
        if not paths:
            return
        try:
            s = self.conditions()
        except ValueError:
            messagebox.showerror(APP_NAME, "計測条件には数値を入力してください")
            return
        if self.n_done >= self.n_total:
            self.n_total = self.n_done = 0
        for p in paths:
            it = self.items[p]
            it["status"] = "待ち"
            self.update_row(p)
            self.jobs.put(("measure", self.gen, p, self.make_args(s, it["roi"] or "auto", self.crop_of(it))))
            self.n_total += 1
        self.btn_cancel.configure(state="normal")
        self.update_progress()

    def run(self, all_files):
        paths = list(self.files) if all_files else self.selected_files()
        if not paths:
            messagebox.showinfo(APP_NAME, "計測する画像がありません")
            return
        self.save_last()
        self.enqueue(paths)

    def cancel(self):
        self.gen += 1
        try:
            while True:
                self.jobs.get_nowait()
        except queue.Empty:
            pass
        for p, it in self.items.items():
            if it["status"] in ("待ち", "計測中"):
                it["status"] = "中止"
                self.update_row(p)
        self.n_total = self.n_done = 0
        self.btn_cancel.configure(state="disabled")
        self.pbar["value"] = 0
        self.status.set("中止しました")

    def _worker(self):
        while True:
            job = self.jobs.get()
            kind, gen = job[0], job[1]
            if gen != self.gen:
                continue
            if kind == "measure":
                _, _, p, args = job
                self.q.put(("start", gen, p))
                try:
                    r = rl.measure_image(p, args)
                    res = r.pop("res", None)       # 大きい配列は持たない（なぞって補正に要る分だけ圧縮して残す）
                    if res is not None and res.get("mask") is not None:
                        m = res["mask"]
                        r["snapres"] = {"mask_bits": np.packbits(m), "mask_shape": m.shape, "f": res["f"],
                                        "off": res.get("off", (0, 0)), "roi": res["roi"], "mark": res["mark"],
                                        "gray_w": res["gray"].shape[1]}
                    self.q.put(("measured", gen, p, r, None))
                except Exception as e:
                    self.q.put(("measured", gen, p, None, f"{type(e).__name__}: {e}"))
            elif kind == "save":
                _, _, items, out_dir, opts = job
                try:
                    self.q.put(("saved", gen, self._write_outputs(items, out_dir, opts, gen), None))
                except Exception as e:
                    self.q.put(("saved", gen, None, str(e)))

    def poll_queue(self):
        try:
            while True:
                m = self.q.get_nowait()
                if m[1] != self.gen:
                    continue
                if m[0] == "start":
                    p = m[2]
                    if p in self.items:
                        self.items[p]["status"] = "計測中"
                        self.update_row(p)
                        self.status.set(f"計測中 ({self.n_done + 1}/{self.n_total}): {p.name}")
                elif m[0] == "measured":
                    _, _, p, r, err = m
                    self.n_done += 1
                    if p in self.items:
                        it = self.items[p]
                        it["data"], it["error"] = r, err
                        it["status"] = "エラー" if err else ("印なし" if not r["mark"] else "OK")
                        self.apply_choice(it)
                        self.update_row(p)
                        if p == self.cur:
                            self.show_result()
                            self.draw_overlay()
                    self.update_progress()
                elif m[0] == "saveprog":
                    _, _, i, n, name = m
                    self.status.set(f"保存中 ({i + 1}/{n}): {name}")
                    self.pbar["value"] = i / n
                elif m[0] == "saved":
                    self.saving = False
                    self.btn_save.configure(state="normal")
                    self.pbar["value"] = 1.0
                    _, _, written, err = m
                    if err:
                        self.status.set("保存できませんでした")
                        messagebox.showerror(APP_NAME, err)
                    else:
                        self.status.set(f"保存しました ({len(written)} ファイル)")
                        messagebox.showinfo(APP_NAME, "保存しました:\n" + "\n".join(written[:15]) +
                                            (f"\n… ほか {len(written) - 15} ファイル" if len(written) > 15 else ""))
        except queue.Empty:
            pass
        self.root.after(100, self.poll_queue)

    def update_progress(self):
        if self.n_total == 0:
            return
        self.pbar["value"] = self.n_done / self.n_total
        if self.n_done >= self.n_total:
            done = [it for it in self.items.values() if it["data"] or it["error"]]
            ng = sum(1 for it in done if it["status"] != "OK")
            self.status.set(f"計測完了: {self.n_total} 枚" + (f" (うち要確認 {ng} 枚)" if ng else "") +
                            "。「Excel用にコピー」か「結果を保存」で取り出せます")
            self.btn_cancel.configure(state="disabled")

    def update_row(self, p):
        it = self.items.get(p)
        if it is None or not self.tree.exists(str(p)):
            return
        lv = rv = ""
        if it["data"] and it["status"] not in ("待ち", "計測中"):
            sides = {row.get("side"): row for row in it["data"]["rows"]}
            lv, rv = (self.length_text(sides.get(k)) for k in ("左", "右"))
        tags = [t for t, on in (("範囲", it["roi"]), ("手動", it["force"] or it["excl"])) if on]
        state = it["status"] + (f" ({'・'.join(tags)})" if tags and it["status"] in ("OK", "印なし") else "")
        self.tree.item(str(p), values=(lv, rv, state),
                       tags=("ng",) if it["status"] in ("エラー", "印なし") else ())

    @staticmethod
    def length_text(row):
        if not row or row["length_px"] == "":
            return "なし"
        return fmt(row["length_mm"], 1) if row["length_mm"] != "" else f"{row['length_px']:.0f}px"

    # ---------- 結果の表示 ----------
    def show_result(self):
        if hasattr(self, "crop_label"):
            self.show_crop()
        it = self.items.get(self.cur) if self.cur else None
        d = it["data"] if it else None
        self.btn_auto_roi.configure(state="normal" if it and it["roi"] else "disabled")
        self.btn_undo_pick.configure(state="normal" if it and (it["force"] or it["excl"] or it.get("snap")) else "disabled")
        if it and (it["roi"] or d):
            for var, v in zip(self.roi_vars, it["roi"] or d["roi"]):
                var.set(str(int(v)))
        if not it or not d:
            msg = "計測待ち…" if it and it["status"] in ("待ち", "計測中") else "—"
            self.res_left.set(f"左: {msg}")
            self.res_right.set("右: —")
            self.res_scale.set("")
            self.res_roi.set("")
            self.res_note.set(it["error"] if it and it["error"] else "")
            return
        sides = {row.get("side"): row for row in d["rows"]}
        for k, var in (("左", self.res_left), ("右", self.res_right)):
            row = sides.get(k)
            if not row or row["length_px"] == "":
                var.set(f"{k}: 検出なし")
            elif row["length_mm"] != "":
                var.set(f"{k}: {row['length_mm']:.1f} mm")
            else:
                var.set(f"{k}: {row['length_px']:.0f} px")
        if d["mark"]:
            kind = d["mark"].get("kind") or "印"
            self.res_scale.set(f"10 cm ({kind}): {d['mark']['length_px']:.1f} px  →  {d['scale']:.3f} px/mm")
        else:
            self.res_scale.set("10 cm の基準: 見つかりません")
        x, y, w, h = d["roi"]
        self.res_roi.set(f"測定範囲: {'手動で指定' if it['roi'] else d['roi_from']}  ({x}, {y}, {w}×{h})")
        notes = []
        if not d["mark"]:
            notes.append("10 cm の基準（青テープ、なければ緑テープの黒線）が見つからないため mm は出せません (px のみ)。")
        if d["roi_from"].startswith("画像全体") and not it["roi"]:
            notes.append("水槽が見つからないので画像全体を測りました。画像上を左ドラッグで範囲を指定してください。")
        if it["force"] or it["excl"]:
            notes.append("線をクリックして選び直した結果です。")
        for r in d["rows"]:
            if r["length_px"] == "" and "記憶" in (r.get("note") or ""):
                notes.append(f"{r['side']}: 記憶した根元の近くに根がありません。")
        if any(r["length_px"] == "" for r in d["rows"]):
            notes.append("根が見つからない側があります (育成不良なら問題ありません)。")
        self.res_note.set("\n".join(notes))

    # ---------- プレビュー ----------
    def preview_selected(self):
        sel = self.selected_files()
        if not sel or sel[0] == self.cur:
            return
        p = sel[0]
        try:
            img = Image.fromarray(np.asarray(rl.load_image(p))).convert("RGB")
        except Exception as e:
            messagebox.showerror(APP_NAME, f"画像を開けません:\n{p}\n{e}")
            return
        size_changed = self.img is None or img.size != self.img.size
        self.cur, self.img = p, img
        if size_changed:
            self.zoom, self.center = 1.0, None
        self.show_result()
        self.show_image()

    MAX_PIXEL_SIZE = 32.0

    def _canvas_size(self):
        return max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)

    def _fit_scale(self):
        w, h = self.img.size
        cw, ch = self._canvas_size()
        return min(cw / w, ch / h)

    def _limit_zoom(self, zoom, fit):
        return min(max(zoom, min(1.0, 1.0 / fit)), max(1.0, self.MAX_PIXEL_SIZE / fit))

    def _clamp_view(self):
        w, h = self.img.size
        cw, ch = self._canvas_size()
        fit = self._fit_scale()
        self.zoom = self._limit_zoom(self.zoom, fit)
        s = fit * self.zoom
        cx, cy = self.center if self.center else (w / 2, h / 2)
        hw, hh = cw / 2 / s, ch / 2 / s
        cx = w / 2 if w * s <= cw else min(max(cx, hw), w - hw)
        cy = h / 2 if h * s <= ch else min(max(cy, hh), h - hh)
        self.center, self.scale = (cx, cy), s
        self.ox, self.oy = cw / 2 - cx * s, ch / 2 - cy * s

    def show_image(self):
        if self.img is None:
            return
        self._clamp_view()
        w, h = self.img.size
        cw, ch = self._canvas_size()
        s, ox, oy = self.scale, self.ox, self.oy
        ix0, iy0 = max(0, int(np.floor(-ox / s))), max(0, int(np.floor(-oy / s)))
        ix1, iy1 = min(w, int(np.ceil((cw - ox) / s))), min(h, int(np.ceil((ch - oy) / s)))
        px0, py0 = round(ix0 * s + ox), round(iy0 * s + oy)
        dw, dh = max(1, round(ix1 * s + ox) - px0), max(1, round(iy1 * s + oy) - py0)
        crop = self.img.crop((ix0, iy0, ix1, iy1))
        crop = crop.resize((dw, dh), Image.NEAREST if s >= 1 else Image.BILINEAR,
                           reducing_gap=None if s >= 1 else 2.0)
        self.photo = ImageTk.PhotoImage(crop)
        self.canvas.delete("img")
        self.canvas.create_image(px0, py0, anchor="nw", image=self.photo, tags="img")
        self.canvas.tag_lower("img")
        self.zoom_label.set(f"{s * 100:.0f}%")
        self.hbar.set(max(0.0, -ox / (w * s)), min(1.0, (cw - ox) / (w * s)))
        self.vbar.set(max(0.0, -oy / (h * s)), min(1.0, (ch - oy) / (h * s)))
        self.draw_overlay()

    def _c(self, x, y):
        return x * self.scale + self.ox, y * self.scale + self.oy

    def _path_coords(self, path):
        pts = np.asarray(path, float)
        if len(pts) > 2:  # 画面に描くだけなので間引く
            k = max(1, int(1.5 / max(self.scale, 1e-3)))
            pts = np.vstack([pts[::k], pts[-1:]])
        xy = np.column_stack([pts[:, 1] * self.scale + self.ox, pts[:, 0] * self.scale + self.oy])
        return xy.ravel().tolist()

    def _label(self, x, y, text, color, anchor="w"):
        c = self.canvas
        t = c.create_text(x, y, text=text, fill=color, anchor=anchor, font=("", 12, "bold"), tags="ov")
        bb = c.bbox(t)
        r = c.create_rectangle(bb[0] - 3, bb[1] - 1, bb[2] + 3, bb[3] + 1, fill="#000000",
                               outline="", stipple="gray50", tags="ov")
        c.tag_lower(r, t)

    def draw_overlay(self):
        c = self.canvas
        c.delete("ov")
        it = self.items.get(self.cur) if self.cur else None
        if self.img is not None and self.crop_mode:   # 切り抜く範囲を選んでいる間は、その枠だけを出す
            if self.crop_sel:
                x, y, w, h = self.crop_sel
                W, H = self.img.size
                for box in ((0, 0, W, y), (0, y + h, W, H), (0, y, x, y + h), (x + w, y, W, y + h)):
                    if box[2] > box[0] and box[3] > box[1]:
                        c.create_rectangle(*self._c(box[0], box[1]), *self._c(box[2], box[3]), fill="#000000",
                                           stipple="gray50", outline="", tags="ov")
                c.create_rectangle(*self._c(x, y), *self._c(x + w, y + h), outline="#ffffff", width=2, tags="ov")
            return
        cc = self.crop_of(it) if it else self.crop
        if self.img is not None and cc:
            x, y, w, h = rl.crop_box((self.img.size[1], self.img.size[0]), cc)
            c.create_rectangle(*self._c(x, y), *self._c(x + w, y + h), outline="#ffffff", dash=(2, 4), tags="ov")
        if self.img is None or not it or not it["data"]:
            return
        d = it["data"]
        x, y, w, h = d["roi"]
        c.create_rectangle(*self._c(x, y), *self._c(x + w, y + h), outline=ROI_COLOR, width=2, tags="ov")
        sx = d["split"]
        c.create_line(*self._c(sx, y), *self._c(sx, y + h), fill=ROI_COLOR, dash=(4, 4), tags="ov")
        if d["mark"]:
            (y1, x1), (y2, _) = d["mark"]["top"], d["mark"]["bottom"]
            xa = x1 - 35
            c.create_line(*self._c(xa, y1), *self._c(xa, y2), fill=MARK_COLOR, width=3, tags="ov")
            for yy in (y1, y2):
                c.create_line(*self._c(x1 - 60, yy), *self._c(x1 + 20, yy), fill=MARK_COLOR, width=2, tags="ov")
            lx, ly = self._c(x1 + 25, (y1 + y2) / 2)
            self._label(lx, ly, f"10 cm\n{d['mark']['length_px']:.0f} px", MARK_COLOR)
        picked_ids = {id(p) for p in d["picked"]}
        cand_ids = {id(p) for p in d["cands"]}
        for ln in d.get("lines", d["cands"]):
            if id(ln) in picked_ids or len(ln["path"]) < 2:
                continue
            if line_key(ln) in it["excl"]:
                c.create_line(*self._path_coords(ln["path"]), fill="#ff4040", width=2, dash=(4, 3), tags="ov")
            elif self.show_cands.get():
                main = id(ln) in cand_ids
                c.create_line(*self._path_coords(ln["path"]), fill=CAND_COLOR if main else "#b07040",
                              width=2 if main else 1, tags="ov")
        if self.base_mem and "sel" in d:
            R = d["sel"]["radius"] * w * self.scale
            for side, (fx, fy) in self.base_mem.items():
                mx, my = self._c(x + fx * w, y + fy * h)
                c.create_oval(mx - R, my - R, mx + R, my + R, outline="#ffffff", dash=(3, 3), tags="ov")
                c.create_text(mx, my - R - 2, text=f"{side}の根元", fill="#ffffff", anchor="s",
                              font=("", 9), tags="ov")
        rows = {row.get("side"): row for row in d["rows"]}
        for p in d["picked"]:
            if len(p["path"]) > 1:
                c.create_line(*self._path_coords(p["path"]), fill=SIDE_COLORS[p["side"]], width=3, tags="ov")
            bx, by = self._c(p["base"][1], p["base"][0])
            c.create_oval(bx - 4, by - 4, bx + 4, by + 4, outline="#ffffff", width=2, tags="ov")
            tx, ty = self._c(p["tip"][1], p["tip"][0])
            self._label(tx + 8, ty + 10, f"{p['side']} {self.length_text(rows.get(p['side']))}"
                        + (" mm" if rows[p["side"]]["length_mm"] != "" else ""), SIDE_COLORS[p["side"]])
        if self.snap_mode:   # 補正線の動かせる点（黄色が根元）
            for sn in it.get("snap", {}).values():
                g = sn.get("guide")
                if g is None or len(g) < 2:
                    continue
                c.create_line(*[v for y, x in g for v in self._c(x, y)], fill="#ffe14a", dash=(4, 4), tags="ov")
                for i, (y, x) in enumerate(g):
                    cx, cy = self._c(x, y)
                    r = 5.5 if i == 0 else 4.5
                    c.create_oval(cx - r, cy - r, cx + r, cy + r, fill="#ffe14a" if i == 0 else "#ffffff",
                                  outline="#000000", width=1.5, tags="ov")

    # ---------- 拡大・移動 ----------
    def zoom_by(self, factor, x=None, y=None):
        if self.img is None:
            return
        cw, ch = self._canvas_size()
        if x is None:
            x, y = cw / 2, ch / 2
        ix, iy = (x - self.ox) / self.scale, (y - self.oy) / self.scale
        fit = self._fit_scale()
        self.zoom = self._limit_zoom(self.zoom * factor, fit)
        s = fit * self.zoom
        self.center = (ix + (cw / 2 - x) / s, iy + (ch / 2 - y) / s)
        self.show_image()

    def zoom_fit(self):
        if self.img is not None:
            self.zoom, self.center = 1.0, None
            self.show_image()

    def zoom_100(self):
        if self.img is not None:
            self.zoom = 1.0 / self._fit_scale()
            self.show_image()

    def on_pan_start(self, e):
        if self.img is not None:
            self.pan = (e.x, e.y, self.center)
            self.canvas.configure(cursor="fleur")

    def on_pan(self, e):
        if self.img is None or not self.pan:
            return
        x0, y0, (cx, cy) = self.pan
        self.center = (cx - (e.x - x0) / self.scale, cy - (e.y - y0) / self.scale)
        self.show_image()

    def on_pan_end(self, e):
        self.pan = None
        self.canvas.configure(cursor="crosshair")

    def _scroll(self, axis, *args):
        if self.img is None:
            return
        w, h = self.img.size
        cw, ch = self._canvas_size()
        size, view = (w, cw / self.scale) if axis == "x" else (h, ch / self.scale)
        cx, cy = self.center
        v = cx if axis == "x" else cy
        if args[0] == "moveto":
            v = float(args[1]) * size + view / 2
        elif args[0] == "scroll":
            v += int(args[1]) * view * (0.1 if args[2] == "units" else 0.9)
        self.center = (v, cy) if axis == "x" else (cx, v)
        self.show_image()

    def _img_xy(self, e):
        return (e.x - self.ox) / self.scale, (e.y - self.oy) / self.scale

    def on_hover(self, e):
        if self.img is None:
            return
        w, h = self.img.size
        ix, iy = self._img_xy(e)
        info = f"カーソル位置: X={int(ix)}  Y={int(iy)}" if 0 <= ix < w and 0 <= iy < h else ""
        cursor = "crosshair"
        if not self.drag:
            ln, side = self.hit_line(e) if not (self.crop_mode or self.snap_mode) else (None, None)
            if ln is not None:
                cursor = "hand2"
                picked = any(ln is p for p in self.items[self.cur]["data"]["picked"])
                info += ("   ← クリックでこの線を除外" if picked else f"   ← クリックでこの線を「{side}」の根にする")
            else:
                mode = self.roi_mode(e)
                if mode == "move":
                    cursor = "fleur"
                    info += "   ← ドラッグで枠を移動"
                elif isinstance(mode, set):
                    cursor = ("sizing" if len(mode) == 2 else
                              "sb_h_double_arrow" if mode & {"l", "r"} else "sb_v_double_arrow")
                    info += "   ← ドラッグで枠の辺を動かす"
        self.canvas.configure(cursor=cursor)
        self.pixel_info.set(info)

    # ---------- 測定範囲 (黄色の枠) を手で直す ----------
    def cur_roi(self):
        if self.crop_mode:
            return self.crop_sel
        it = self.items.get(self.cur) if self.cur else None
        if not it:
            return None
        if it["roi"]:
            return it["roi"]
        return it["data"]["roi"] if it["data"] else None

    def roi_mode(self, e):
        """カーソルが枠のどこにあるか: 辺の集合 {"l","r","t","b"} / "move" (内側) / "new" (外側)。"""
        roi = self.cur_roi()
        if roi is None:
            return "new"
        x, y, w, h = roi
        (x0, y0), (x1, y1) = self._c(x, y), self._c(x + w, y + h)
        tol = 7
        in_x, in_y = x0 - tol <= e.x <= x1 + tol, y0 - tol <= e.y <= y1 + tol
        edges = set()
        if in_y and abs(e.x - x0) <= tol:
            edges.add("l")
        elif in_y and abs(e.x - x1) <= tol:
            edges.add("r")
        if in_x and abs(e.y - y0) <= tol:
            edges.add("t")
        elif in_x and abs(e.y - y1) <= tol:
            edges.add("b")
        if edges:
            return edges
        if x0 < e.x < x1 and y0 < e.y < y1:
            return "move"
        return "new"

    def on_press(self, e):
        if self.img is None or self.cur is None:
            return
        if self.snap_mode:
            h = self.hit_handle(e)
            if h:
                side, i = h
                self.hdrag = {"side": side, "i": i, "g": np.array(self.items[self.cur]["snap"][side]["guide"], float),
                              "moved": False}
                return
            ix, iy = self._img_xy(e)
            self.stroke = [(iy, ix)]
            return
        self.drag = {"sx": e.x, "sy": e.y, "start": self._img_xy(e), "mode": self.roi_mode(e),
                     "roi": self.cur_roi(), "moved": False}

    def _drag_roi(self, e):
        dg = self.drag
        (ax, ay), (bx, by) = dg["start"], self._img_xy(e)
        mode, roi = dg["mode"], dg["roi"]
        w, h = self.img.size
        if mode == "new" or roi is None:
            x0, x1, y0, y1 = ax, bx, ay, by
        else:
            x0, y0, x1, y1 = roi[0], roi[1], roi[0] + roi[2], roi[1] + roi[3]
            dx, dy = bx - ax, by - ay
            if mode == "move":   # 大きさを保ったまま画像の中に収める
                bw, bh = x1 - x0, y1 - y0
                x0 = min(max(x0 + dx, 0), w - bw)
                y0 = min(max(y0 + dy, 0), h - bh)
                x1, y1 = x0 + bw, y0 + bh
            else:
                if "l" in mode:
                    x0 += dx
                if "r" in mode:
                    x1 += dx
                if "t" in mode:
                    y0 += dy
                if "b" in mode:
                    y1 += dy
        x0, x1 = sorted((min(max(x0, 0), w), min(max(x1, 0), w)))
        y0, y1 = sorted((min(max(y0, 0), h), min(max(y1, 0), h)))
        return int(round(x0)), int(round(y0)), int(round(x1 - x0)), int(round(y1 - y0))

    def on_motion(self, e):
        if self.hdrag is not None:
            ix, iy = self._img_xy(e)
            self.hdrag["g"][self.hdrag["i"]] = (iy, ix)
            self.hdrag["moved"] = True
            self.canvas.delete("stroke")
            self.canvas.create_line(*[v for y, x in self.hdrag["g"] for v in self._c(x, y)], fill="#ffe14a",
                                    width=2, dash=(6, 4), tags="stroke")
            return
        if self.snap_mode and self.stroke is not None:
            ix, iy = self._img_xy(e)
            ly, lx = self.stroke[-1]
            if np.hypot(iy - ly, ix - lx) * self.scale >= 3:
                self.stroke.append((iy, ix))
                self.canvas.delete("stroke")
                self.canvas.create_line(*[v for y, x in self.stroke for v in self._c(x, y)], fill="#ffe14a",
                                        width=2, dash=(6, 4), tags="stroke")
            return
        dg = self.drag
        if not dg:
            return
        if not dg["moved"] and abs(e.x - dg["sx"]) + abs(e.y - dg["sy"]) < 5:
            return
        dg["moved"] = True
        x, y, w, h = self._drag_roi(e)
        self.canvas.delete("drag")
        self.canvas.create_rectangle(*self._c(x, y), *self._c(x + w, y + h), outline="#ffffff", width=2,
                                     dash=(6, 3), tags="drag")
        self.canvas.create_line(*self._c(x + w / 2, y), *self._c(x + w / 2, y + h), fill="#ffffff",
                                dash=(2, 4), tags="drag")
        if not self.crop_mode:
            for var, v in zip(self.roi_vars, (x, y, w, h)):
                var.set(str(v))

    def on_release(self, e):
        if self.hdrag is not None:
            hd, self.hdrag = self.hdrag, None
            self.canvas.delete("stroke")
            if hd["moved"]:
                self.apply_guide(hd["g"], hd["side"])
            return
        if self.snap_mode and self.stroke is not None:
            st, self.stroke = self.stroke, None
            self.canvas.delete("stroke")
            self.finish_snap(st)
            return
        dg, self.drag = self.drag, None
        if not dg:
            return
        self.canvas.delete("drag")
        if self.crop_mode:
            if dg["moved"]:
                r = self._drag_roi_from(dg, e)
                if r[2] >= 30 and r[3] >= 30:
                    self.crop_sel = r
                    self.btn_crop_apply.configure(state="normal")
                    self.btn_crop_one.configure(state="normal")
            self.draw_overlay()
            return
        if not dg["moved"]:          # クリック: 線を採用・除外する
            self.click_line(e)
            return
        roi = self._drag_roi_from(dg, e)
        if roi[2] < 30 or roi[3] < 30:
            self.show_result()
            return
        self.set_roi(roi)

    def _drag_roi_from(self, dg, e):
        self.drag = dg
        try:
            return self._drag_roi(e)
        finally:
            self.drag = None

    def set_roi(self, roi, paths=None):
        paths = paths or [self.cur]
        for p in paths:
            self.items[p]["roi"] = tuple(int(v) for v in roi)
        self.enqueue(paths)
        self.show_result()

    def apply_typed_roi(self):
        if self.cur is None:
            return
        try:
            x, y, w, h = (int(float(v.get())) for v in self.roi_vars)
        except ValueError:
            messagebox.showerror(APP_NAME, "X / Y / 幅 / 高さ には数値を入力してください")
            return
        if w < 30 or h < 30:
            messagebox.showerror(APP_NAME, "幅と高さは 30 以上にしてください")
            return
        self.set_roi((x, y, w, h))

    def roi_to_all(self):
        roi = self.cur_roi()
        if roi is None:
            return
        if not messagebox.askyesno(APP_NAME, f"測定範囲 X={roi[0]} Y={roi[1]} 幅={roi[2]} 高さ={roi[3]} を、"
                                             "リストの全画像とこれから追加する画像に使いますか?\n"
                                             "(カメラの位置を固定して撮っている場合に便利です)"):
            return
        shape = self.items[self.cur]["data"]["shape"] if self.items[self.cur]["data"] else None
        same = [p for p in self.files if not self.items[p]["data"] or self.items[p]["data"]["shape"] == shape]
        self.fixed_roi = tuple(int(v) for v in roi)
        self.set_roi(roi, same)
        if len(same) < len(self.files):
            messagebox.showinfo(APP_NAME, f"画像の大きさ (画素数) が違う {len(self.files) - len(same)} 枚には"
                                          "使わず、自動の範囲のままにしました。")

    def reset_roi(self):
        if self.cur not in self.items:
            return
        paths = [self.cur]
        if self.fixed_roi and messagebox.askyesno(APP_NAME, "全画像の測定範囲を自動に戻しますか?\n"
                                                            "(「いいえ」ならこの画像だけ戻します)"):
            self.fixed_roi = None
            paths = list(self.files)
        for p in paths:
            self.items[p]["roi"] = None
        self.enqueue(paths)
        self.show_result()

    # ---------- 線をクリックして根を選び直す ----------
    def hit_line(self, e):
        """カーソルの近くにある線 (根の候補) と、その線がどちら側か。"""
        it = self.items.get(self.cur) if self.cur else None
        if self.img is None or not it or not it["data"] or it["status"] in ("待ち", "計測中"):
            return None, None
        d = it["data"]
        ix, iy = self._img_xy(e)
        best, bd = None, 8 / self.scale
        for ln in d.get("lines", d["cands"]):
            pts = np.asarray(ln["path"], float)
            if len(pts) < 2:
                continue
            dist = np.hypot(pts[:, 0] - iy, pts[:, 1] - ix).min()
            if dist < bd:
                best, bd = ln, dist
        if best is None:
            return None, None
        return best, ("左" if best["base"][1] < d["split"] else "右")

    def click_line(self, e):
        ln, side = self.hit_line(e)
        if ln is None:
            return
        it = self.items[self.cur]
        k = line_key(ln)
        if any(ln is p for p in it["data"]["picked"]):     # 緑 → 除外
            it["excl"].add(k)
            it["force"].pop(side, None)
        else:                                              # 橙・除外済み → この側の根として採用
            it["excl"].discard(k)
            it["force"][side] = k
        self.apply_choice(it)
        self.update_row(self.cur)
        self.show_result()
        self.draw_overlay()

    def reset_choice(self):
        it = self.items.get(self.cur)
        if it:
            it["force"], it["excl"], it["snap"] = {}, set(), {}
            self.apply_choice(it)
            self.update_row(self.cur)
            self.show_result()
            self.draw_overlay()

    def apply_choice(self, it):
        """自動の選び方 (記憶した根元があればその近くから) に、クリックでの採用・除外を反映して左右の根を決める。"""
        d = it["data"]
        if not d or not d["rows"] or "side" not in d["rows"][0] or "sel" not in d:
            return
        lines = d.get("lines", d["cands"])
        scale = d["scale"]
        picked = []
        for row in d["rows"]:
            side = row["side"]
            best, note = None, ""
            if side in it.get("snap", {}):     # なぞって補正した側は、その線を使う
                best, note = it["snap"][side], "なぞって補正"
            elif side in it["force"]:
                best = next((c for c in lines if line_key(c) == it["force"][side]), None)
                note = "クリックで選択" if best is not None else ""
            if best is None:
                best, note = rl.pick_root(lines, side, d["split"], d["roi"], d["sel"],
                                          None if self.target.get() == "leaf" else self.base_mem.get(side),
                                          it["excl"])
                if best is None and it["excl"]:
                    note += " (除外後)"
            row.update(length_px="", length_mm="", base_x="", base_y="", tip_x="", tip_y="", note=note)
            if best is not None:
                best["side"] = side
                picked.append(best)
                L = float(best["length"])
                row.update(length_px=round(L, 1), length_mm=round(L / scale, 2) if scale else "",
                           base_x=int(best["base"][1]), base_y=int(best["base"][0]),
                           tip_x=int(best["tip"][1]), tip_y=int(best["tip"][0]))
        d["picked"] = picked

    # ---------- 測るもの (根 / 葉) ----------
    def on_target(self):
        """根と葉では測り方が違うので、手で直した測定範囲と線の選び直しは捨てて全画像を測り直す。"""
        self.fixed_roi = None
        for it in self.items.values():
            it.update(roi=None, force={}, excl=set(), snap={})
        self.save_last()
        self.status.set("葉（地上部）を測ります。茎の付け根から葉先まで、葉の中心をたどります"
                        if self.target.get() == "leaf" else "根を測ります")
        self.enqueue(list(self.files))

    # ---------- なぞって補正 ----------
    def toggle_snap(self):
        if self.crop_mode:
            self.toggle_crop()
        self.snap_mode = not self.snap_mode
        self.btn_snap_tb.configure(text="✎ 補正をやめる" if self.snap_mode else "✎ なぞって補正")
        self.status.set("根（葉）の根元から先端まで、大まかに左ドラッグでなぞってください。近くの中心線に吸い付けて測ります。"
                        "直すとき: 白い点をドラッグ／線の一部をなぞり直す／点をダブルクリックで削除"
                        "（右ドラッグで移動）。やめるときはもう一度ボタン" if self.snap_mode else "")
        self.draw_overlay()

    def snap_radius(self, d) -> float:
        """なぞった線から探す幅 (元の画像の px)。4 mm。"""
        return max(12.0, 4 * d["scale"]) if d.get("scale") else 30.0

    def hit_handle(self, e):
        """画面上でクリックした所に近い補正線の点 (側, 番号)。"""
        it = self.items.get(self.cur)
        if not it:
            return None
        for side, sn in it.get("snap", {}).items():
            for i, (y, x) in enumerate(sn.get("guide", [])):
                cx, cy = self._c(x, y)
                if np.hypot(cx - e.x, cy - e.y) <= 8:
                    return side, i
        return None

    def on_double(self, e):
        """補正線の点をダブルクリックで消して測り直す（両端は消せない）。"""
        if not self.snap_mode:
            return
        h = self.hit_handle(e)
        if not h:
            return
        side, i = h
        g = np.array(self.items[self.cur]["snap"][side]["guide"], float)
        if 0 < i < len(g) - 1:
            self.apply_guide(np.delete(g, i, axis=0), side)

    def finish_snap(self, stroke):
        it = self.items.get(self.cur)
        d = it["data"] if it else None
        if not d or len(stroke) < 2:
            return
        if np.hypot(stroke[-1][0] - stroke[0][0], stroke[-1][1] - stroke[0][1]) * self.scale < 15 and len(stroke) < 6:
            return
        E = max(self.snap_radius(d), 12 / self.scale)
        for side, sn in list(it.get("snap", {}).items()):   # 補正済みの線の上から始めたら、その部分のなぞり直し
            if sn.get("guide") is not None:
                g = rl.splice_guide(sn["guide"], stroke, E)
                if g is not None:
                    self.apply_guide(g, side)
                    return
        self.apply_guide(np.array(stroke, float), None)

    def apply_guide(self, guide, old_side):
        """なぞり線 guide から根（葉）の中心に吸い付けて測り、その側の値を置き換える。"""
        it = self.items.get(self.cur)
        d = it["data"] if it else None
        if not d:
            return
        guide = np.asarray(guide, float)
        sn = None
        try:
            sr = d.get("snapres")
            if sr:
                m = np.unpackbits(sr["mask_bits"])[:int(np.prod(sr["mask_shape"]))].reshape(sr["mask_shape"]).astype(bool)
                sn = rl.snap_trace({"mask": m, "f": sr["f"], "off": sr["off"], "roi": sr["roi"], "mark": sr["mark"],
                                    "gray_w": sr["gray_w"]}, [tuple(q) for q in guide])
        except Exception as ex:   # 補正できなかったら、なぞった線をそのまま使う
            print("snap failed:", ex, file=sys.stderr)
        if sn is None:
            dd = np.diff(guide, axis=0)
            sn = {"length": float(np.hypot(dd[:, 0], dd[:, 1]).sum()), "path": guide, "base": guide[0],
                  "tip": guide[-1], "depth": 0.0}
        sn["guide"] = rl.simplify_line(guide, max(2.0, 0.5 * d["scale"]) if d.get("scale") else 4.0).round(1)
        side = "左" if sn["base"][1] < d["split"] else "右"
        snaps = it.setdefault("snap", {})
        if old_side and old_side != side:
            snaps.pop(old_side, None)
        snaps[side] = sn
        self.apply_choice(it)
        self.update_row(self.cur)
        self.show_result()
        self.draw_overlay()
        row = next((r for r in d["rows"] if r.get("side") == side), None)
        if row:
            self.status.set(f"{side}: {self.length_text(row)}{' mm' if row['length_mm'] != '' else ' px'}"
                            f"（{'直して測り直しました' if old_side else 'なぞって補正'}）。直すとき: 白い点をドラッグ／線の一部をなぞり直す／"
                            "点をダブルクリックで削除。元に戻すときは「根の選び直しを取り消す」")

    # ---------- 切り抜き (トリミング) ----------
    def toggle_crop(self):
        if self.crop_mode:
            self.crop_mode = False
        elif self.img is None:
            messagebox.showinfo(APP_NAME, "先に画像を追加して、一覧から選んでください")
            return
        else:
            self.crop_mode = True
            c = self.crop_of(self.items[self.cur]) if self.cur in self.items else self.crop
            self.crop_sel = rl.crop_box((self.img.size[1], self.img.size[0]), c) if c else None
        self.btn_crop.configure(text="やめる" if self.crop_mode else "切り抜く範囲を選ぶ")
        self.btn_crop_tb.configure(text="✂ やめる" if self.crop_mode else "✂ 切り抜き")
        st = "normal" if self.crop_mode and self.crop_sel else "disabled"
        self.btn_crop_apply.configure(state=st)
        self.btn_crop_one.configure(state=st)
        self.show_crop()
        self.draw_overlay()

    def apply_crop(self):
        if not self.crop_sel or self.img is None:
            return
        W, H = self.img.size
        x, y, w, h = self.crop_sel
        self.set_crop([round(x / W, 5), round(y / H, 5), round(w / W, 5), round(h / H, 5)])
        self.status.set("全画像をこの範囲で切り抜いて測り直します")

    def apply_crop_one(self):
        """画角が違う画像だけ、別の範囲で切り抜く。"""
        if not self.crop_sel or self.img is None or self.cur not in self.items:
            return
        W, H = self.img.size
        x, y, w, h = self.crop_sel
        it = self.items[self.cur]
        it.update(crop=[round(x / W, 5), round(y / H, 5), round(w / W, 5), round(h / H, 5)],
                  roi=None, force={}, excl=set(), snap={})
        self.crop_mode = False
        self.btn_crop.configure(text="切り抜く範囲を選ぶ")
        self.btn_crop_tb.configure(text="✂ 切り抜き")
        self.btn_crop_apply.configure(state="disabled")
        self.btn_crop_one.configure(state="disabled")
        self.show_crop()
        self.enqueue([self.cur])
        self.draw_overlay()
        self.status.set("この画像だけを切り抜いて測り直します")

    def clear_crop(self):
        if self.crop_mode:
            self.toggle_crop()
        own = [p for p, it in self.items.items() if it.get("crop")]
        if self.crop or own:
            for p in own:
                self.items[p]["crop"] = None
            self.set_crop(None)
            self.status.set("切り抜きを解除して、元の画像で測り直します")

    def set_crop(self, crop):
        """切り抜く範囲を変えたら、手で直した測定範囲と根の選び直しは捨てて全画像を測り直す。"""
        self.crop = crop
        self.crop_mode = False
        self.btn_crop.configure(text="切り抜く範囲を選ぶ")
        self.btn_crop_tb.configure(text="✂ 切り抜き")
        self.btn_crop_apply.configure(state="disabled")
        self.btn_crop_one.configure(state="disabled")
        self.fixed_roi = None
        for it in self.items.values():
            it.update(roi=None, force={}, excl=set(), snap={})
        self.save_last()
        self.show_crop()
        self.enqueue(list(self.files))
        self.draw_overlay()

    def show_crop(self):
        if self.crop_mode:
            t = ("画像の上をドラッグして、水槽と青いテープが入るように囲んでください（辺・角で伸び縮み、内側で移動）。"
                 "囲んだら「全画像をこの範囲で切り抜く」か、画角が違う画像なら「この画像だけ」。")
        elif self.cur in self.items and self.items[self.cur].get("crop"):
            c = self.items[self.cur]["crop"]
            t = (f"この画像は個別に切り抜いて測っています（左 {c[0]:.0%}・上 {c[1]:.0%}・幅 {c[2]:.0%}・高さ {c[3]:.0%}）。"
                 "画角が違う画像は、その画像を選んで「この画像だけ」で範囲を選び直せます。")
        elif self.crop:
            c = self.crop
            t = (f"全画像を切り抜いて測っています（左 {c[0]:.0%}・上 {c[1]:.0%}・幅 {c[2]:.0%}・高さ {c[3]:.0%}。"
                 "白い点線の枠）。あとから追加した画像にも使います。")
        else:
            t = "切り抜きなし。撮ったままの写真は、ここで水槽の周りを囲むと測れます。"
        self.crop_label.set(t)

    # ---------- 根元の位置を記憶する ----------
    def remember_bases(self):
        it = self.items.get(self.cur) if self.cur else None
        d = it["data"] if it else None
        if not d or not d["picked"]:
            messagebox.showinfo(APP_NAME, "この画像には測った根 (緑の線) がありません。\n"
                                          "先に線をクリックして正しい根を選んでから記憶してください。")
            return
        rx, ry, rw, rh = d["roi"]
        for pk in d["picked"]:
            self.base_mem[pk["side"]] = [round(float(pk["base"][1] - rx) / rw, 4),
                                         round(float(pk["base"][0] - ry) / rh, 4)]
        self.after_memory_change()
        self.status.set("根元の位置を記憶しました。全画像で、記憶した根元の近くから始まる根だけを測ります")

    def forget_bases(self):
        self.base_mem = {}
        self.after_memory_change()
        self.status.set("根元の記憶を消しました")

    def after_memory_change(self):
        self.save_last()
        for p, it in self.items.items():
            self.apply_choice(it)
            self.update_row(p)
        self.show_mem()
        self.show_result()
        self.draw_overlay()

    def show_mem(self):
        if not self.base_mem:
            self.mem_label.set("根元の記憶: なし (左右それぞれ範囲の上の方から自動で探す)")
        else:
            parts = [f"{k} (横 {v[0] * 100:.0f}%, 縦 {v[1] * 100:.0f}%)" for k, v in sorted(self.base_mem.items())]
            self.mem_label.set("根元の記憶: " + "  ".join(parts))

    # ---------- 取り出し ----------
    HEADER = ["画像", "左_mm", "右_mm", "左_px", "右_px", "10cm印_px", "px_per_mm", "mm_per_px",
              "測定範囲_x", "測定範囲_y", "測定範囲_幅", "測定範囲_高さ", "範囲の決め方", "二値化しきい値", "備考", "フォルダ"]

    def table(self, paths=None):
        out = []
        for p in paths or self.files:
            it = self.items.get(p)
            if not it or not it["data"]:
                continue
            d = it["data"]
            sides = {row.get("side"): row for row in d["rows"]}
            L, R = sides.get("左", {}), sides.get("右", {})
            first = d["rows"][0]
            notes = [f"{k}: {row.get('note') or '検出なし'}" for k, row in (("左", L), ("右", R))
                     if row.get("length_px", "") == ""]
            if self.base_mem:
                notes.append("根元の記憶を使用")
            notes += [f"{k}: {row['note']}" for k, row in (("左", L), ("右", R))
                      if row.get("note") in ("クリックで選択", "なぞって補正")]
            if it["excl"]:
                notes.append(f"除外した線 {len(it['excl'])} 本")
            if not d["mark"]:
                notes.insert(0, "10cmの印が見つからない")
            x, y, w, h = d["roi"]
            out.append([p.name, L.get("length_mm", ""), R.get("length_mm", ""), L.get("length_px", ""),
                        R.get("length_px", ""), first["mark_px"], first["px_per_mm"], first["mm_per_px"],
                        x, y, w, h, "手動" if it["roi"] else d["roi_from"], first["threshold"],
                        " / ".join(notes), str(p.parent)])
        return out

    def copy_results(self):
        rows = self.table()
        if not rows:
            messagebox.showinfo(APP_NAME, "コピーできる計測結果がありません")
            return
        lines = (["\t".join(self.HEADER)] if self.copy_header.get() else [])
        lines += ["\t".join(str(v) for v in r) for r in rows]
        self.root.clipboard_clear()
        self.root.clipboard_append("\n".join(lines) + "\n")
        self.root.update()
        self.status.set(f"コピーしました: {len(rows)} 枚分{' + 見出し' if self.copy_header.get() else ''}"
                        " (Excel にそのまま貼り付けられます)")

    def save_results(self):
        if self.saving:
            return
        done = [p for p in self.files if self.items[p]["data"]]
        if not done:
            messagebox.showinfo(APP_NAME, "保存できる計測結果がありません")
            return
        if self.n_done < self.n_total and not messagebox.askyesno(
                APP_NAME, "まだ計測中の画像があります。計測済みの分だけ保存しますか?"):
            return
        out_dir = self.out_dir.get().strip()
        if out_dir and not Path(out_dir).is_dir():
            messagebox.showerror(APP_NAME, "出力先フォルダが存在しません")
            return
        if not (self.out_csv.get() or self.out_overlay.get()):
            messagebox.showerror(APP_NAME, "出力形式を 1 つ以上選んでください")
            return
        try:
            settings = self.collect_settings()
        except ValueError:
            messagebox.showerror(APP_NAME, "計測条件には数値を入力してください")
            return
        self.save_last()
        items = [(p, self.items[p]["data"], bool(self.items[p]["roi"])) for p in done]
        opts = {"csv": self.out_csv.get(), "overlay": self.out_overlay.get(),
                "table": self.table(done), "settings": settings}
        self.saving = True
        self.btn_save.configure(state="disabled")
        self.jobs.put(("save", self.gen, items, out_dir, opts))

    def _write_outputs(self, items, out_dir, opts, gen):
        written = []
        try:
            if opts["csv"]:
                base = Path(out_dir) if out_dir else items[0][0].parent
                stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                csv_path = base / f"根の長さ_{stamp}.csv"
                with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
                    w = csv.writer(fh)
                    w.writerow(self.HEADER)
                    w.writerows(opts["table"])
                written.append(str(csv_path))
                roots = []  # 検出したすべての根（左右ごとに長い順）。将来の一覧用
                for p, d, _ in items:
                    sc = d["scale"]
                    roots += rl.root_list(p.name, d["cands"], d["picked"], d["split"],
                                          lambda px, sc=sc: round(px / sc, 2) if sc else "")
                if roots:
                    all_path = csv_path.with_name(csv_path.stem + "_すべての根.csv")
                    with all_path.open("w", newline="", encoding="utf-8-sig") as fh:
                        w = csv.DictWriter(fh, fieldnames=list(roots[0]))
                        w.writeheader()
                        w.writerows(roots)
                    written.append(str(all_path))
                js = csv_path.with_name(csv_path.stem + "_設定.json")
                js.write_text(json.dumps(dict(opts["settings"], images=[str(p) for p, _, _ in items]),
                                         ensure_ascii=False, indent=2), encoding="utf-8")
            if opts["overlay"]:
                for i, (p, d, manual) in enumerate(items):
                    if gen != self.gen:
                        break
                    self.q.put(("saveprog", gen, i, len(items), p.name))
                    out = (Path(out_dir) if out_dir else p.parent) / f"{p.stem}_check.png"
                    render_check(p, d).save(out)
                    written.append(str(out))
        except PermissionError as e:
            raise PermissionError(f"{Path(e.filename or 'ファイル').name} に書き込めません "
                                  "(Excel などで開いている場合は閉じてください)")
        return written

    def on_close(self):
        if self.n_done < self.n_total and not messagebox.askyesno(APP_NAME, "計測中です。中止して終了しますか?"):
            return
        self.gen += 1
        self.save_last()
        self.root.destroy()


line_key = rl.line_key


def render_check(path: Path, d: dict) -> Image.Image:
    """確認画像: 元画像を暗くして、測った根・測定範囲・10 cm の印を描く。"""
    img = Image.fromarray(np.asarray(rl.load_image(path))).convert("RGB")
    img = Image.eval(img, lambda v: int(v * 0.6))
    W = img.size[0]
    lw = max(2, W // 500)
    g = ImageDraw.Draw(img)
    font, jp = load_font(max(18, W // 60))
    x, y, w, h = d["roi"]
    g.rectangle([x, y, x + w, y + h], outline=ROI_COLOR, width=lw)
    sx = int(d["split"])
    for yy in range(y, y + h, 16):
        g.line([sx, yy, sx, min(yy + 8, y + h)], fill=ROI_COLOR, width=lw)
    for cand in d["cands"]:
        if not any(cand is p for p in d["picked"]) and len(cand["path"]) > 1:
            g.line([(c, r) for r, c in cand["path"][::2]], fill=CAND_COLOR, width=1)
    rows = {row.get("side"): row for row in d["rows"]}
    for p in d["picked"]:
        g.line([(c, r) for r, c in p["path"][::2]] + [(p["tip"][1], p["tip"][0])], fill="#3cff6e",
               width=lw + 2, joint="curve")
        row = rows[p["side"]]
        name = p["side"] if jp else {"左": "L", "右": "R"}[p["side"]]
        txt = f"{name} {row['length_mm']:.1f} mm" if row["length_mm"] != "" else f"{name} {row['length_px']:.0f} px"
        g.text((p["tip"][1] + 10, p["tip"][0] + 10), txt, fill="#3cff6e", font=font,
               stroke_width=3, stroke_fill="#000000")
    if d["mark"]:
        (y1, x1), (y2, _) = d["mark"]["top"], d["mark"]["bottom"]
        g.line([x1 - 35, y1, x1 - 35, y2], fill=MARK_COLOR, width=lw + 1)
        for yy in (y1, y2):
            g.line([x1 - 60, yy, x1 + 20, yy], fill=MARK_COLOR, width=lw)
        g.multiline_text((x1 + 25, (y1 + y2) / 2), f"10 cm\n{d['mark']['length_px']:.0f} px", fill=MARK_COLOR,
                         font=font, stroke_width=3, stroke_fill="#000000")
    return img


def main():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    root.report_callback_exception = lambda *exc: messagebox.showerror(
        APP_NAME, "".join(traceback.format_exception(*exc))[-1500:])
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
