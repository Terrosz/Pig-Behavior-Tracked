# pig_image_ui_ctk_multi_folder_queue.py
import os
import csv
import cv2
import gc
import customtkinter as ctk
from ultralytics import YOLO
from PIL import Image, ImageTk
from datetime import datetime
from collections import Counter
from tkinter import filedialog, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ======== CONFIG ========
CSV_FILE = "Pigbehvior.csv"
SNAPSHOT_DIR = "snapshots_images"
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

model = YOLO("D:/Project/Model/weights/best.pt")
OBJnames = model.names

ROI_SILO = (200, 120, 450, 350)

LABEL_MAPPING = {
    "walkng": "Walking",
    "standing": "Walking",
    "walking": "Walking",
    "eating": "Eating",
    "sleeping": "Sleeping"
}

BATCH_SIZE = 50
BATCH_DELAY_MS = 200

# ======== CSV HEADER ========
def ensure_csv_header():
    header = ["Date", "Time", "Walking", "Eating", "Sleeping", "None"]
    if not os.path.exists(CSV_FILE) or os.path.getsize(CSV_FILE) == 0:
        with open(CSV_FILE, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(header)
ensure_csv_header()

# ======== GUI CONFIG ========
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")
root = ctk.CTk()
root.title("🐷 วิเคราะห์หมูจากหลายโฟลเดอร์ (Queue)")
root.geometry("1366x768")

header_label = ctk.CTkLabel(
    root, text="📂 เลือกหลายโฟลเดอร์เข้า Queue แล้วกด Start",
    font=ctk.CTkFont(size=22, weight="bold"),
    text_color="#FF69B4"
)
header_label.pack(pady=14)

main_frame = ctk.CTkFrame(root)
main_frame.pack(padx=16, pady=8, fill="both", expand=True)

image_panel = ctk.CTkFrame(main_frame)
image_panel.pack(side="left", padx=12, pady=8, fill="both", expand=False)
image_label = ctk.CTkLabel(image_panel, text="")
image_label.pack(padx=8, pady=8)

stats_panel = ctk.CTkFrame(main_frame)
stats_panel.pack(side="right", padx=12, pady=8, fill="y")
stats_text = ctk.CTkLabel(stats_panel, text="ยังไม่มีข้อมูล 🐷", font=ctk.CTkFont(size=14), justify="left")
stats_text.pack(pady=8)

chart_canvas = None

progress_label = ctk.CTkLabel(root, text="")
progress_label.pack()
progress_bar = ctk.CTkProgressBar(root, width=700)
progress_bar.set(0)
progress_bar.pack(pady=6)

# Queue ของโฟลเดอร์
folder_queue = []
queue_label = ctk.CTkLabel(root, text="📂 Queue: (ยังไม่มีโฟลเดอร์)", font=ctk.CTkFont(size=14))
queue_label.pack(pady=6)

# ======== Chart ========
def draw_pie_chart(counts):
    global chart_canvas
    if chart_canvas:
        try:
            chart_canvas.get_tk_widget().destroy()
        except:
            pass
    fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
    if counts:
        labels = [f"{k} 🐽" for k in counts.keys()]
        ax.pie(counts.values(), labels=labels, autopct='%1.1f%%')
    else:
        ax.text(0.5, 0.5, "none", ha='center', va='center', fontsize=14)
    ax.set_title("Behavior", fontsize=14)
    fig.patch.set_facecolor('#FFD9E8')
    chart_canvas = FigureCanvasTkAgg(fig, master=stats_panel)
    chart_canvas.draw()
    chart_canvas.get_tk_widget().pack(pady=8)
    plt.close(fig)
    gc.collect()

# ======== ROI Check ========
def is_in_roi(box, roi):
    x1, y1, x2, y2 = map(int, box)
    roi_x1, roi_y1, roi_x2, roi_y2 = roi
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    return roi_x1 <= cx <= roi_x2 and roi_y1 <= cy <= roi_y2

# ======== Update Stats ========
def update_stats(results, folder_name, time_str):
    detected = []
    for region in results:
        for box in region.boxes:
            cls = int(box.cls[0]) if hasattr(box.cls, "__iter__") else int(box.cls)
            label = OBJnames.get(cls, str(cls)) if isinstance(OBJnames, dict) else OBJnames[cls]
            mapped_label = LABEL_MAPPING.get(label.lower(), "None")
            detected.append(mapped_label)

    counts = Counter(detected)

    # เพิ่ม Eating ถ้าอยู่ใน ROI
    for region in results:
        for box in region.boxes:
            try:
                if is_in_roi(box.xyxy[0], ROI_SILO):
                    counts["Eating"] += 1
            except:
                pass

    # Limit 6 ทุกพฤติกรรม
    for key in ["Walking", "Eating", "Sleeping", "None"]:
        if counts.get(key, 0) > 6:
            counts[key] = 6

    # อัปเดต GUI
    stat_lines = [
        f"📂 Date: {folder_name}",
        f"🕒 Time: {time_str}",
        f"🐖 Total (capped): {sum(counts.values())} pigs"
    ] + [f"- {k}: {v}" for k, v in counts.items()]
    stats_text.configure(text="\n".join(stat_lines))
    draw_pie_chart(counts)

    # เขียน CSV
    row = [
        folder_name, time_str,
        counts.get("Walking", 0),
        counts.get("Eating", 0),
        counts.get("Sleeping", 0),
        counts.get("None", 0)
    ]
    try:
        with open(CSV_FILE, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(row)
    except PermissionError:
        messagebox.showerror("Permission Error", f"ไม่สามารถเขียนไฟล์ CSV: {CSV_FILE}")
    gc.collect()

# ======== Process one image ========
def process_single_image(file_path):
    img = cv2.imread(file_path)
    if img is None:
        stats_text.configure(text=f"❌ ไม่สามารถเปิดรูป: {os.path.basename(file_path)}")
        return
    img_resized = cv2.resize(img, (580, 640))
    results = model(img_resized)
    folder_name = os.path.basename(os.path.dirname(file_path))
    filename = os.path.basename(file_path)
    try:
        time_str = filename.split("_")[1].split(".")[0]
        time_str = f"{time_str[0:2]}:{time_str[2:4]}:{time_str[4:6]}"
    except:
        time_str = "00:00:00"

    # วาดกรอบ
    for region in results:
        for box in region.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0]) if hasattr(box.cls, "__iter__") else int(box.cls)
            label = OBJnames.get(cls, str(cls)) if isinstance(OBJnames, dict) else OBJnames[cls]
            display_label = LABEL_MAPPING.get(label.lower(), label)
            cv2.rectangle(img_resized, (x1, y1), (x2, y2), (255, 105, 180), 2)
            cv2.putText(img_resized, display_label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # วาด ROI
    x1, y1, x2, y2 = ROI_SILO
    cv2.rectangle(img_resized, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(img_resized, "ROI - Silo", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    update_stats(results, folder_name, time_str)

    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    imgtk = ImageTk.PhotoImage(Image.fromarray(img_rgb))
    image_label.configure(image=None)
    image_label.image = imgtk
    image_label.configure(image=imgtk)

    fname = datetime.now().strftime("%Y%m%d_%H%M%S") + "_upload.jpg"
    cv2.imwrite(os.path.join(SNAPSHOT_DIR, fname), img_resized)

# ======== Process folder ========
def process_images_in_folder(folder_path, batch_size=BATCH_SIZE, callback=None):
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith((".jpg", ".png"))]
    image_files.sort()
    total = len(image_files)

    if total == 0:
        if callback:
            root.after(10, callback)
        return

    def process_batch(start_index=0):
        end_index = min(start_index + batch_size, total)
        for i, fname in enumerate(image_files[start_index:end_index], start=start_index):
            process_single_image(os.path.join(folder_path, fname))
            progress_bar.set((i + 1) / total)
            progress_label.configure(text=f"{os.path.basename(folder_path)}: {i + 1}/{total}")
        gc.collect()
        if end_index < total:
            root.after(BATCH_DELAY_MS, lambda: process_batch(end_index))
        else:
            progress_bar.set(0)
            if callback:
                root.after(100, callback)

    root.after(10, lambda: process_batch(0))

# ======== Queue Control ========
def add_folders_to_queue():
    selected = filedialog.askdirectory(mustexist=True, title="เลือกโฟลเดอร์ (วัน)")
    if selected:
        folder_queue.append(selected)
        update_queue_label()

def update_queue_label():
    if folder_queue:
        text = "📂 Queue:\n" + "\n".join([f"{i+1}. {os.path.basename(f)}" for i, f in enumerate(folder_queue)])
    else:
        text = "📂 Queue: (ยังไม่มีโฟลเดอร์)"
    queue_label.configure(text=text)

def start_queue_processing():
    if not folder_queue:
        messagebox.showinfo("Info", "ยังไม่มีโฟลเดอร์ใน Queue")
        return
    current = {"idx": 0}
    total = len(folder_queue)

    def process_next():
        idx = current["idx"]
        if idx >= total:
            messagebox.showinfo("Done", "✅ ประมวลผลครบทุกโฟลเดอร์")
            progress_label.configure(text="Done")
            return
        folder = folder_queue[idx]
        stats_text.configure(text=f"Processing {os.path.basename(folder)} ({idx+1}/{total})")
        current["idx"] += 1
        process_images_in_folder(folder, batch_size=BATCH_SIZE, callback=process_next)

    process_next()

# ======== Buttons ========
btn_frame = ctk.CTkFrame(root)
btn_frame.pack(side="bottom", pady=14, fill="x")

ctk.CTkButton(btn_frame, text="➕ Add Folder to Queue", command=add_folders_to_queue, fg_color="#17a2b8").pack(side="left", padx=12, pady=10)
ctk.CTkButton(btn_frame, text="▶ Start Processing", command=start_queue_processing, fg_color="#28a745").pack(side="left", padx=12, pady=10)
ctk.CTkButton(btn_frame, text="❌ Exit", command=root.destroy, fg_color="#6c757d").pack(side="left", padx=12, pady=10)

root.mainloop()
