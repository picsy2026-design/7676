# -*- coding: utf-8 -*-
# po2_tk.py — نسخة واجهة Tkinter من تطبيق بحث الوجوه (CPU-only)
# متطلبات: mediapipe, face_recognition, Pillow, opencv-python, scikit-learn, tqdm
#
# هذه النسخة: فهرسة تسلسلية (stable single-threaded) لتجنب crashes الناجمة عن تهيئة MediaPipe/TensorFlow متزامنة.

import os
# خفّض رسائل TensorFlow قبل استيراد mediapipe/tf
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import sys
import time
import pickle
import traceback
from pathlib import Path
import io

import cv2
import numpy as np

try:
    import mediapipe as mp
    import face_recognition
    from sklearn.metrics.pairwise import cosine_similarity
    from PIL import Image, ImageTk
except Exception as e:
    print("خطأ: بعض الحزم الضرورية غير متاحة.", file=sys.stderr)
    print("تأكد من تثبيت: face_recognition mediapipe scikit-learn pillow opencv-python tqdm", file=sys.stderr)
    print("رسالة الخطأ:", e, file=sys.stderr)
    sys.exit(1)

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tqdm import tqdm

# ---------- إعداد Mediapipe face mesh (واحد global — آمن في التنفيذ التسلسلي) ----------
mp_face = mp.solutions.face_mesh
try:
    face_mesh = mp_face.FaceMesh(static_image_mode=True, max_num_faces=1,
                                 refine_landmarks=True,
                                 min_detection_confidence=0.5)
except Exception as e:
    print(f"Failed to create global FaceMesh: {e}", file=sys.stderr)
    traceback.print_exc()
    face_mesh = None

# ---------- مجموعات مؤشرات landmarks لمناطق الوجه (MediaPipe indices) ----------
LEFT_EYE_IDX = [33, 7, 163, 144, 145, 153, 154, 155, 133]
RIGHT_EYE_IDX = [263, 249, 390, 373, 374, 380, 381, 382, 362]
NOSE_IDX = [1, 2, 98, 327, 168, 6]
MOUTH_IDX = [13, 14, 78, 308, 317, 402, 267]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

# ---------- وظائف مساعدة ----------
def load_image_cv2(path):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    except Exception:
        return None

def cv2_to_pil(img_rgb):
    return Image.fromarray(img_rgb)

def pil_image_to_bytes(img_pil, maxsize=(200, 200)):
    img = img_pil.copy()
    img.thumbnail(maxsize)
    with io.BytesIO() as output:
        img.save(output, format="PNG")
        return output.getvalue()

def get_landmarks(img_rgb):
    if img_rgb is None or face_mesh is None:
        return None
    h, w = img_rgb.shape[:2]
    try:
        results = face_mesh.process(img_rgb)
    except Exception as e:
        print(f"Error in face_mesh.process: {e}", file=sys.stderr)
        traceback.print_exc()
        return None
    if not results or not results.multi_face_landmarks:
        return None
    lm = results.multi_face_landmarks[0]
    pts = []
    for p in lm.landmark:
        pts.append((int(p.x * w), int(p.y * h)))
    return pts

def bbox_from_indices(landmarks, indices, img_w, img_h, padding=0.25):
    xs = [landmarks[i][0] for i in indices]
    ys = [landmarks[i][1] for i in indices]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    bw = x2 - x1
    bh = y2 - y1
    pad = int(max(bw, bh) * padding)
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(img_w - 1, x2 + pad)
    y2 = min(img_h - 1, y2 + pad)
    return x1, y1, x2, y2

def crop_rect(img_rgb, rect):
    x1, y1, x2, y2 = rect
    if x2 <= x1 or y2 <= y1:
        return None
    return img_rgb[y1:y2, x1:x2]

def get_face_rect_from_landmarks(landmarks, img_w, img_h, padding=0.4):
    xs = [p[0] for p in landmarks]
    ys = [p[1] for p in landmarks]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    bw = x2 - x1
    bh = y2 - y1
    pad = int(max(bw, bh) * padding)
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(img_w - 1, x2 + pad)
    y2 = min(img_h - 1, y2 + pad)
    return x1, y1, x2, y2

def get_embedding_fr(img_rgb):
    if img_rgb is None:
        return None
    try:
        encs = face_recognition.face_encodings(img_rgb)
        if len(encs) > 0:
            return np.array(encs[0], dtype=np.float32)
    except Exception as e:
        print(f"face_recognition.face_encodings error: {e}", file=sys.stderr)
        traceback.print_exc()
    return None

def get_embedding_fr_with_location(img_rgb, rect=None):
    if img_rgb is None:
        return None
    try:
        if rect:
            x1, y1, x2, y2 = rect
            top, right, bottom, left = y1, x2, y2, x1
            encs = face_recognition.face_encodings(img_rgb, [(top, right, bottom, left)])
        else:
            encs = face_recognition.face_encodings(img_rgb)
        if encs:
            return np.array(encs[0], dtype=np.float32)
    except Exception as e:
        print(f"face_recognition (with location) error: {e}", file=sys.stderr)
        traceback.print_exc()
    return None

# ---------- فهرسة المجلد (تسلسلي - single-threaded) ----------
def build_index(folder_path, cache_path, progress_callback=None):
    folder = Path(folder_path)
    files = [str(p.resolve()) for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
    files.sort()
    index = {}

    # حاول تحميل الكاش
    cached = {}
    if cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path, 'rb') as f:
                cached = pickle.load(f)
        except Exception:
            cached = {}

    total = len(files)
    processed = 0
    for path in files:
        try:
            mtime = os.path.getmtime(path)
            if path in cached and cached[path].get('mtime') == mtime:
                index[path] = cached[path]
                ok = True
            else:
                img = load_image_cv2(path)
                if img is not None:
                    img = cv2.resize(img, (400, 300))  # أو أقل
                if img is None:
                    print(f"Skipping {path}: failed to load image", file=sys.stderr)
                    ok = False
                else:
                    h, w = img.shape[:2]
                    try:
                        landmarks = get_landmarks(img)
                    except Exception as e:
                        print(f"Landmarks error for {path}: {e}", file=sys.stderr)
                        traceback.print_exc()
                        landmarks = None
                        print("PROCESSING:", path)
                    used_fallback_location = False
                    if landmarks is None:
                        try:
                            boxes = face_recognition.face_locations(img)
                        except Exception as e:
                            print(f"face_recognition.face_locations error for {path}: {e}", file=sys.stderr)
                            traceback.print_exc()
                            boxes = []
                        if boxes:
                            top, right, bottom, left = boxes[0]
                            face_rect = (left, top, right, bottom)
                            face_crop = crop_rect(img, face_rect)
                            used_fallback_location = True
                        else:
                            print(f"Skipping {path}: no landmarks and no face_recognition box", file=sys.stderr)
                            ok = False
                            face_crop = None
                            face_rect = None
                    else:
                        face_rect = get_face_rect_from_landmarks(landmarks, w, h)
                        face_crop = crop_rect(img, face_rect)

                    emb_global = None
                    if face_crop is not None:
                        emb_global = get_embedding_fr(face_crop)
                    if emb_global is None and face_rect is not None:
                        emb_global = get_embedding_fr_with_location(img, face_rect)
                    if emb_global is None:
                        print(f"Skipping {path}: failed to compute global embedding (used_fallback_location={used_fallback_location})", file=sys.stderr)
                        ok = False
                    else:
                        # أجزاء الوجه (محاولة إن أمكن)
                        emb_eyes = None
                        emb_nose = None
                        emb_mouth = None
                        if landmarks is not None:
                            try:
                                le_rect = bbox_from_indices(landmarks, LEFT_EYE_IDX, w, h, padding=0.35)
                                re_rect = bbox_from_indices(landmarks, RIGHT_EYE_IDX, w, h, padding=0.35)
                                le = crop_rect(img, le_rect)
                                re = crop_rect(img, re_rect)
                                if le is not None and re is not None:
                                    eyes_crop = np.concatenate([le, re], axis=1)
                                elif le is not None:
                                    eyes_crop = le
                                elif re is not None:
                                    eyes_crop = re
                                else:
                                    eyes_crop = None
                            except Exception:
                                eyes_crop = None

                            try:
                                nose_rect = bbox_from_indices(landmarks, NOSE_IDX, w, h, padding=0.35)
                                nose_crop = crop_rect(img, nose_rect)
                            except Exception:
                                nose_crop = None
                            try:
                                mouth_rect = bbox_from_indices(landmarks, MOUTH_IDX, w, h, padding=0.35)
                                mouth_crop = crop_rect(img, mouth_rect)
                            except Exception:
                                mouth_crop = None

                            emb_eyes = get_embedding_fr(eyes_crop) if eyes_crop is not None else None
                            emb_nose = get_embedding_fr(nose_crop) if nose_crop is not None else None
                            emb_mouth = get_embedding_fr(mouth_crop) if mouth_crop is not None else None

                        rec = {
                            'mtime': mtime,
                            'emb_global': emb_global,
                            'emb_eyes': emb_eyes,
                            'emb_nose': emb_nose,
                            'emb_mouth': emb_mouth,
                            'face_rect': face_rect
                        }
                        index[path] = rec
                        print(f"Indexed {path}: ok=True (used_fallback_location={used_fallback_location})", file=sys.stderr)
                        ok = True
            processed += 1
            if progress_callback:
                try:
                    progress_callback(path, ok)
                except Exception:
                    pass
        except Exception as e:
            print(f"Error processing {path}: {e}", file=sys.stderr)
            traceback.print_exc()
            processed += 1
            if progress_callback:
                try:
                    progress_callback(path, False)
                except Exception:
                    pass

    # احفظ الكاش
    if cache_path:
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(index, f)
        except Exception:
            pass
    return index

# ---------- البحث في الفهرس ----------
def weighted_similarity(query_embs, target_embs, weights):
    total_weight = 0.0
    score = 0.0
    for key in ['global', 'eyes', 'nose', 'mouth']:
        w = weights.get(key, 0.0)
        q = query_embs.get('emb_' + key)
        t = target_embs.get('emb_' + key)
        if q is None or t is None:
            continue
        s = cosine_similarity(q.reshape(1, -1), t.reshape(1, -1))[0][0]
        score += w * s
        total_weight += w
    if total_weight == 0:
        return 0.0
    return score / total_weight

def search_index(query_path, index, weights=None, top_k=10):
    if weights is None:
        weights = {'global': 0.3, 'eyes': 0.35, 'nose': 0.2, 'mouth': 0.15}

    img = load_image_cv2(query_path)
    if img is None:
        raise ValueError("Failed to load query image")

    # 🔥 مهم جدًا: تصغير الصورة
    img = cv2.resize(img, (800, 600))

    h, w = img.shape[:2]

    print("Processing query image...")

    # ✅ حماية mediapipe
    try:
        landmarks = get_landmarks(img)
    except Exception as e:
        print("mediapipe crash:", e)
        landmarks = None

    # ✅ fallback آمن
    if landmarks is None:
        try:
            boxes = face_recognition.face_locations(img)
        except Exception as e:
            print("face_recognition error:", e)
            boxes = []

        if not boxes:
            print("❌ لا يوجد وجه في الصورة")
            return []

        top, right, bottom, left = boxes[0]
        face_rect = (left, top, right, bottom)
    else:
        face_rect = get_face_rect_from_landmarks(landmarks, w, h)

    face_crop = crop_rect(img, face_rect)

    q_global = None
    if face_crop is not None:
        try:
            q_global = get_embedding_fr(face_crop)
        except Exception as e:
            print("embedding error:", e)

    if q_global is None:
        try:
            q_global = get_embedding_fr_with_location(img, face_rect)
        except Exception as e:
            print("fallback embedding error:", e)

    if q_global is None:
        print("❌ فشل استخراج مميزات الوجه")
        return []

    # 🔥 عطل أجزاء الوجه لو تسبب مشاكل
    q_eyes = None
    q_nose = None
    q_mouth = None

    if landmarks is not None:
        try:
            le_rect = bbox_from_indices(landmarks, LEFT_EYE_IDX, w, h, padding=0.35)
            re_rect = bbox_from_indices(landmarks, RIGHT_EYE_IDX, w, h, padding=0.35)
            le = crop_rect(img, le_rect)
            re = crop_rect(img, re_rect)
            eyes_crop = np.concatenate([le, re], axis=1) if le is not None and re is not None else None
        except Exception:
            eyes_crop = None

        try:
            nose_rect = bbox_from_indices(landmarks, NOSE_IDX, w, h, padding=0.35)
            nose_crop = crop_rect(img, nose_rect)
        except Exception:
            nose_crop = None

        try:
            mouth_rect = bbox_from_indices(landmarks, MOUTH_IDX, w, h, padding=0.35)
            mouth_crop = crop_rect(img, mouth_rect)
        except Exception:
            mouth_crop = None

        try:
            q_eyes = get_embedding_fr(eyes_crop) if eyes_crop is not None else None
            q_nose = get_embedding_fr(nose_crop) if nose_crop is not None else None
            q_mouth = get_embedding_fr(mouth_crop) if mouth_crop is not None else None
        except Exception as e:
            print("partial embeddings error:", e)

    q_embs = {
        'emb_global': q_global,
        'emb_eyes': q_eyes,
        'emb_nose': q_nose,
        'emb_mouth': q_mouth
    }

    results = []
    for path, rec in index.items():
        try:
            score = weighted_similarity(q_embs, {
                'emb_global': rec.get('emb_global'),
                'emb_eyes': rec.get('emb_eyes'),
                'emb_nose': rec.get('emb_nose'),
                'emb_mouth': rec.get('emb_mouth'),
            }, weights)
            results.append((path, score))
        except Exception as e:
            print(f"Error comparing with {path}:", e)

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]

# ---------- واجهة Tkinter ----------
class FaceSearchApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("بحث تشابه الوجوه — CPU-only (Tkinter)")
        self.geometry("1000x700")
        self.minsize(800, 600)

        self.index = {}
        self.index_lock = None  # ليس هناك تعدد خيوط الآن
        self.indexing_thread = None
        self.photo_refs = {}
        self.result_buttons = {}

        self.create_widgets()

    def create_widgets(self):
        top_frame = ttk.Frame(self)
        top_frame.pack(fill=tk.X, padx=8, pady=6)

        ttk.Label(top_frame, text="مجلد الصور:").grid(row=0, column=0, sticky=tk.W)
        self.folder_var = tk.StringVar()
        self.folder_entry = ttk.Entry(top_frame, textvariable=self.folder_var, width=60)
        self.folder_entry.grid(row=0, column=1, padx=4, sticky=tk.W)
        ttk.Button(top_frame, text="استعرض...", command=self.browse_folder).grid(row=0, column=2, padx=4)
        ttk.Button(top_frame, text="فهرس المجلد (Index)", command=self.on_index).grid(row=0, column=3, padx=4)

        ttk.Label(top_frame, text="ملف الكاش:").grid(row=1, column=0, sticky=tk.W, pady=(6,0))
        self.cache_var = tk.StringVar(value=".face_index_cpu.pkl")
        self.cache_entry = ttk.Entry(top_frame, textvariable=self.cache_var, width=60)
        self.cache_entry.grid(row=1, column=1, padx=4, sticky=tk.W)
        ttk.Label(top_frame, text="(يُحفظ في المسار المحدد)").grid(row=1, column=2, columnspan=2, sticky=tk.W)

        mid_frame = ttk.Frame(self)
        mid_frame.pack(fill=tk.X, padx=8, pady=6)

        ttk.Label(mid_frame, text="صورة الاستعلام (Query):").grid(row=0, column=0, sticky=tk.W)
        self.query_var = tk.StringVar()
        self.query_entry = ttk.Entry(mid_frame, textvariable=self.query_var, width=60)
        self.query_entry.grid(row=0, column=1, padx=4, sticky=tk.W)
        ttk.Button(mid_frame, text="تحميل...", command=self.browse_query).grid(row=0, column=2, padx=4)
        ttk.Button(mid_frame, text="عرض", command=self.show_query_preview).grid(row=0, column=3, padx=4)

        weights_frame = ttk.LabelFrame(self, text="أوزان المناطق")
        weights_frame.pack(fill=tk.X, padx=8, pady=4)

        self.w_eyes = tk.DoubleVar(value=35.0)
        self.w_nose = tk.DoubleVar(value=25.0)
        self.w_mouth = tk.DoubleVar(value=15.0)
        self.w_global = tk.DoubleVar(value=25.0)

        ttk.Label(weights_frame, text="العيون").grid(row=0, column=0, sticky=tk.W, padx=4)
        ttk.Scale(weights_frame, variable=self.w_eyes, from_=0, to=100, orient=tk.HORIZONTAL, length=300).grid(row=0, column=1, padx=4, pady=2)
        ttk.Label(weights_frame, text="الأنف").grid(row=1, column=0, sticky=tk.W, padx=4)
        ttk.Scale(weights_frame, variable=self.w_nose, from_=0, to=100, orient=tk.HORIZONTAL, length=300).grid(row=1, column=1, padx=4, pady=2)
        ttk.Label(weights_frame, text="الفم").grid(row=2, column=0, sticky=tk.W, padx=4)
        ttk.Scale(weights_frame, variable=self.w_mouth, from_=0, to=100, orient=tk.HORIZONTAL, length=300).grid(row=2, column=1, padx=4, pady=2)
        ttk.Label(weights_frame, text="الوجه الكامل").grid(row=3, column=0, sticky=tk.W, padx=4)
        ttk.Scale(weights_frame, variable=self.w_global, from_=0, to=100, orient=tk.HORIZONTAL, length=300).grid(row=3, column=1, padx=4, pady=2)

        search_frame = ttk.Frame(self)
        search_frame.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(search_frame, text="أعلى نتائج:").grid(row=0, column=0, sticky=tk.W)
        self.topk_var = tk.StringVar(value="10")
        ttk.Entry(search_frame, textvariable=self.topk_var, width=6).grid(row=0, column=1, padx=4, sticky=tk.W)
        ttk.Button(search_frame, text="بحث", command=self.on_search).grid(row=0, column=2, padx=6)

        prog_frame = ttk.Frame(self)
        prog_frame.pack(fill=tk.X, padx=8, pady=4)
        self.prog_var = tk.DoubleVar(value=0.0)
        self.progress = ttk.Progressbar(prog_frame, variable=self.prog_var, maximum=100)
        self.progress.pack(fill=tk.X, side=tk.LEFT, expand=True, padx=(0,6))
        self.status_lbl = ttk.Label(prog_frame, text="جاهز")
        self.status_lbl.pack(side=tk.LEFT)

        results_outer = ttk.Frame(self)
        results_outer.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        left_col = ttk.Frame(results_outer)
        left_col.pack(side=tk.LEFT, fill=tk.Y, padx=(0,8))
        ttk.Label(left_col, text="معاينة الاستعلام:").pack(anchor=tk.NW)
        self.query_canvas = tk.Canvas(left_col, width=300, height=300, bg="#eee")
        self.query_canvas.pack(pady=4)
        self.query_image_id = None

        right_col = ttk.Frame(results_outer)
        right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ttk.Label(right_col, text="نتائج البحث:").pack(anchor=tk.NW)
        self.results_canvas = tk.Canvas(right_col)
        self.results_scrollbar = ttk.Scrollbar(right_col, orient="vertical", command=self.results_canvas.yview)
        self.results_canvas.configure(yscrollcommand=self.results_scrollbar.set)
        self.results_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.results_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_inner = ttk.Frame(self.results_canvas)
        self.results_inner_id = self.results_canvas.create_window((0,0), window=self.results_inner, anchor='nw')
        self.results_inner.bind("<Configure>", self._on_results_configure)
        self.results_canvas.bind('<Configure>', self._on_canvas_configure)

        self.clear_results()

    def _on_results_configure(self, event):
        self.results_canvas.configure(scrollregion=self.results_canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        canvas_width = event.width
        self.results_canvas.itemconfig(self.results_inner_id, width=canvas_width)

    def clear_results(self):
        for child in self.results_inner.winfo_children():
            child.destroy()
        self.photo_refs.clear()
        self.result_buttons.clear()

    def browse_folder(self):
        d = filedialog.askdirectory()
        if d:
            self.folder_var.set(d)

    def browse_query(self):
        f = filedialog.askopenfilename(filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.bmp;*.tiff")])
        if f:
            self.query_var.set(f)
            self.show_query_preview()

    def show_query_preview(self):
        qpath = self.query_var.get()
        if not qpath or not os.path.exists(qpath):
            messagebox.showwarning("تنبيه", "اختر صورة استعلام صحيحة")
            return
        img = load_image_cv2(qpath)
        if img is None:
            messagebox.showerror("خطأ", "فشل تحميل الصورة")
            return
        pil = cv2_to_pil(img)
        pil.thumbnail((300, 300))
        tkimg = ImageTk.PhotoImage(pil)
        self.photo_refs['query'] = tkimg
        self.query_canvas.delete("all")
        self.query_canvas.create_image(150, 150, image=tkimg)

    def on_index(self):
        folder = self.folder_var.get()
        cache = self.cache_var.get() or '.face_index_cpu.pkl'
        if not folder or not os.path.isdir(folder):
            messagebox.showwarning("تنبيه", "اختر مجلد صحيح أولاً")
            return
        total_files = len([p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTS])
        self.prog_var.set(0)
        self.status_lbl.config(text="جاري الفهرسة...")
        print(f"Starting indexing: total_files={total_files}, cache={cache}", file=sys.stderr)

        def cb(path, ok):
            # تحديث تقدم بسيط
            try:
                processed = len([1 for _ in Path(folder).rglob("*") if _.suffix.lower() in IMAGE_EXTS])  # not accurate but keep UI responsive
            except Exception:
                processed = 0
            # نحدّث الواجهة بناءً على تقدم نسبي صناعي (لن يؤثر على استقرار)
            self.after(0, lambda: self.prog_var.set(0))
            self.after(0, lambda: self.status_lbl.config(text=f"قيد الفهرسة..."))

        # build_index هنا تنفذ تسلسلياً وتعيد dict
        idx = build_index(folder, cache, progress_callback=cb)
        self.index = idx
        self.prog_var.set(100)
        self.status_lbl.config(text=f"تم الفهرسة: {len(idx)} صورة")
        messagebox.showinfo("تم", f"الفهرسة انتهت.\nعدد الصور المفهرسة: {len(idx)}")

    def on_search(self):
        qpath = self.query_var.get()
        if not qpath or not os.path.exists(qpath):
            messagebox.showwarning("تنبيه", "اختر صورة استعلام صحيحة")
            return
        if not self.index:
            messagebox.showwarning("تنبيه", "لا يوجد فهرس. نفّذ عملية الفهرسة أولاً.")
            return

        try:
            weyes = float(self.w_eyes.get())
            wnose = float(self.w_nose.get())
            wmouth = float(self.w_mouth.get())
            wglobal = float(self.w_global.get())
        except Exception:
            messagebox.showwarning("تنبيه", "قيمة الأوزان غير صحيحة")
            return

        total = weyes + wnose + wmouth + wglobal
        if total == 0:
            messagebox.showwarning("تنبيه", "اختر أوزانًا غير صفرية")
            return

        weights = {
            'eyes': weyes / total,
            'nose': wnose / total,
            'mouth': wmouth / total,
            'global': wglobal / total
        }
        topk = 10
        try:
            if self.topk_var.get().isdigit():
                topk = int(self.topk_var.get())
        except Exception:
            topk = 10

        self.status_lbl.config(text="جاري البحث...")
        try:
            results = search_index(self.query_var.get(), self.index, weights=weights, top_k=topk)
        except Exception as e:
            messagebox.showerror("خطأ أثناء البحث", str(e))
            self.status_lbl.config(text="جاهز")
            return
        self.display_results(results)
        self.status_lbl.config(text=f"تم البحث — نتائج: {len(results)}")
        self.prog_var.set(100)

    def display_results(self, results):
        self.clear_results()
        if not results:
            ttk.Label(self.results_inner, text="لا نتائج").pack(anchor=tk.W, padx=6, pady=6)
            return
        for i, (path, score) in enumerate(results):
            row = ttk.Frame(self.results_inner, padding=4)
            row.pack(fill=tk.X, padx=4, pady=2)
            img = load_image_cv2(path)
            if img is not None:
                img = cv2.resize(img, (400, 300))  # أو أقل
            if img is None:
                continue
            pil = cv2_to_pil(img)
            pil.thumbnail((160, 160))
            tkimg = ImageTk.PhotoImage(pil)
            self.photo_refs[f"res_{i}"] = tkimg
            img_lbl = ttk.Label(row, image=tkimg)
            img_lbl.pack(side=tk.LEFT)
            info_frame = ttk.Frame(row)
            info_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
            ttk.Label(info_frame, text=os.path.basename(path), width=50).pack(anchor=tk.W)
            ttk.Label(info_frame, text=f"{score:.4f}").pack(anchor=tk.W, pady=(2,6))
            def make_open_cb(p=path):
                def cb():
                    try:
                        if sys.platform.startswith('win'):
                            os.startfile(p)
                        elif sys.platform.startswith('darwin'):
                            os.system(f'open "{p}"')
                        else:
                            os.system(f'xdg-open "{p}"')
                    except Exception as e:
                        messagebox.showerror("خطأ", f"تعذّر فتح الملف: {e}")
                return cb
            btn = ttk.Button(info_frame, text="فتح", command=make_open_cb())
            btn.pack(anchor=tk.W)
            self.result_buttons[f"btn_{i}"] = btn

if __name__ == '__main__':
    app = FaceSearchApp()
    app.mainloop()