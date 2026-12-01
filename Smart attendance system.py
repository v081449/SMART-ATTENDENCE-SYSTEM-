

import os
import csv
import time
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)



APP_TITLE = "SmartAttend | AI Face Recognition"


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ROSTER_FILE = os.path.join(BASE_DIR, "students.csv")
EXCEL_FILE = os.path.join(BASE_DIR, "attendance.xlsx")

FACE_SIZE = (50, 50)
IMAGES_PER_STUDENT = 30


DISTANCE_THRESHOLD = 18.0

DEMO_STUDENTS = []

os.makedirs(DATASET_DIR, exist_ok=True)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

knn_model = None
decision_tree_model = None
random_forest_model = None
model_is_trained = False

camera = None
camera_running = False
session_active = False
session_id = None
session_date = None
present_students = {}   
current_frame_photo = None



def load_or_create_roster():
    if not os.path.exists(ROSTER_FILE):
        with open(ROSTER_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Student_ID", "Name"])
            writer.writerows(DEMO_STUDENTS)

    df = pd.read_csv(ROSTER_FILE, dtype=str).fillna("")
    if "Student_ID" not in df.columns or "Name" not in df.columns:
        raise ValueError("students.csv must contain Student_ID and Name columns.")
    return df


roster_df = load_or_create_roster()


def refresh_roster_table():
    for item in roster_table.get_children():
        roster_table.delete(item)

    for _, row in roster_df.iterrows():
        sid, name = row["Student_ID"], row["Name"]
        folder = os.path.join(DATASET_DIR, sid)
        image_count = len([
            f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]) if os.path.isdir(folder) else 0

        roster_table.insert(
            "", "end",
            values=(sid, name, image_count, "Ready" if image_count >= 2 else "Needs photos")
        )


def selected_student():
    selection = roster_table.selection()
    if not selection:
        messagebox.showwarning("Select student", "Please select a student from the roster.")
        return None

    values = roster_table.item(selection[0], "values")
    return values[0], values[1]


def add_student():
    global roster_df

    name = name_entry.get().strip()
    if not name:
        messagebox.showwarning("Missing name", "Enter a student name.")
        return

    used_ids = set(roster_df["Student_ID"].astype(str))
    next_number = 1
    while f"S{next_number:03d}" in used_ids:
        next_number += 1
    student_id = f"S{next_number:03d}"

    if (roster_df["Name"].str.lower() == name.lower()).any():
        messagebox.showwarning("Duplicate", "This student name is already registered.")
        return

    new_row = pd.DataFrame([{"Student_ID": student_id, "Name": name}])
    roster_df = pd.concat([roster_df, new_row], ignore_index=True)
    roster_df.to_csv(ROSTER_FILE, index=False)

    os.makedirs(os.path.join(DATASET_DIR, student_id), exist_ok=True)
    name_entry.delete(0, tk.END)
    refresh_roster_table()
    status_var.set(f"Registered {name}. Capture their face images next.")




def prepare_face(gray_face):
    """Normalize a face crop and convert it to a numeric feature vector."""
    face = cv2.resize(gray_face, FACE_SIZE)
    face = cv2.equalizeHist(face)
    feature = face.astype("float32").flatten() / 255.0
    return feature


def capture_student_faces():
    selected = selected_student()
    if selected is None:
        return

    student_id, student_name = selected
    folder = os.path.join(DATASET_DIR, student_id)
    os.makedirs(folder, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Camera error", "Could not open webcam.")
        return

    count = 0
    existing = len([
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    messagebox.showinfo(
        "Capture instructions",
        f"Capturing images for {student_name}.\n"
        "Look at the camera and slowly change your expression/angle.\n"
        "Press Q in the camera window to stop early."
    )

    while count < IMAGES_PER_STUDENT:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.2, 5)

        for (x, y, w, h) in faces:
            crop = gray[y:y+h, x:x+w]
            count += 1
            filename = os.path.join(folder, f"face_{existing + count:03d}.jpg")
            cv2.imwrite(filename, crop)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (40, 200, 90), 2)
            break  

        cv2.putText(
            frame, f"{student_name}: {count}/{IMAGES_PER_STUDENT}",
            (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 220, 100), 2
        )
        cv2.imshow("Capture Student Face - Q to stop", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    refresh_roster_table()
    status_var.set(f"Captured {count} new images for {student_name}.")
    messagebox.showinfo("Capture complete", f"Saved {count} images for {student_name}.")


def load_training_data():
    X, y = [], []

    for _, row in roster_df.iterrows():
        student_id = row["Student_ID"]
        folder = os.path.join(DATASET_DIR, student_id)

        if not os.path.isdir(folder):
            continue

        for filename in os.listdir(folder):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            path = os.path.join(folder, filename)
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue

            X.append(prepare_face(image))
            y.append(student_id)

    return np.asarray(X, dtype="float32"), np.asarray(y)



def train_and_evaluate():
    global knn_model, decision_tree_model, random_forest_model, model_is_trained

    X, y = load_training_data()
    classes, counts = np.unique(y, return_counts=True) if len(y) else ([], [])

    if len(classes) < 2:
        messagebox.showerror(
            "Not enough data",
            "Capture face images for at least 2 students before training."
        )
        return

    if min(counts) < 2:
        messagebox.showerror(
            "Not enough images",
            "Each student needs at least 2 face images. Preferably capture 30 each."
        )
        return

   
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    k = min(3, len(X_train))
    comparison_models = {
        "KNN": KNeighborsClassifier(n_neighbors=k),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    lines = []
    for model_name, model in comparison_models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        acc = accuracy_score(y_test, pred)
        prec = precision_score(y_test, pred, average="macro", zero_division=0)
        rec = recall_score(y_test, pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, pred, average="macro", zero_division=0)
        cm = confusion_matrix(y_test, pred, labels=classes)

        lines.append(
            f"{model_name}\n"
            f"Accuracy : {acc * 100:.2f}%\n"
            f"Precision: {prec * 100:.2f}%\n"
            f"Recall   : {rec * 100:.2f}%\n"
            f"F1-score : {f1 * 100:.2f}%\n"
            f"Confusion Matrix (class order: {', '.join(classes)}):\n{cm}\n"
        )

    
    knn_model = KNeighborsClassifier(n_neighbors=min(3, len(X)))
    decision_tree_model = DecisionTreeClassifier(random_state=42)
    random_forest_model = RandomForestClassifier(n_estimators=100, random_state=42)

    knn_model.fit(X, y)
    decision_tree_model.fit(X, y)
    random_forest_model.fit(X, y)

    model_is_trained = True

    results_text.configure(state="normal")
    results_text.delete("1.0", tk.END)
    results_text.insert(tk.END, "\n".join(lines))
    results_text.configure(state="disabled")

    status_var.set("Models trained. KNN is selected for live attendance recognition.")
    messagebox.showinfo("Training complete", "All three models trained and compared.")




def start_attendance_session():
    global camera, camera_running, session_active
    global session_id, session_date, present_students

    if roster_df.empty:
        messagebox.showwarning("No students", "First add your students using Student Registration.")
        return

    if not model_is_trained:
        messagebox.showwarning("Train first", "Please capture student faces and train the models first.")
        return

   
    missing = []
    for _, row in roster_df.iterrows():
        folder = os.path.join(DATASET_DIR, row["Student_ID"])
        count = len([
            f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]) if os.path.isdir(folder) else 0
        if count < 2:
            missing.append(row["Name"])

    if missing:
        messagebox.showwarning(
            "Missing face data",
            "Capture face images for all registered students before starting.\n\n"
            "Missing: " + ", ".join(missing)
        )
        return

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        messagebox.showerror("Camera error", "Could not open webcam.")
        camera = None
        return

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_date = datetime.now().strftime("%Y-%m-%d")
    present_students = {}

    session_active = True
    camera_running = True

    start_button.configure(state="disabled")
    stop_button.configure(state="normal")
    status_var.set("Attendance session running. Detected students become Present.")

    update_camera_frame()


def update_camera_frame():
    global camera_running, current_frame_photo

    if not camera_running or camera is None:
        return

    ok, frame = camera.read()
    if not ok:
        stop_attendance_session()
        return

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.2, 5)

    for (x, y, w, h) in faces:
        face_crop = gray[y:y+h, x:x+w]
        feature = prepare_face(face_crop).reshape(1, -1)

        distances, _ = knn_model.kneighbors(feature, n_neighbors=1)
        nearest_distance = float(distances[0][0])
        predicted_id = knn_model.predict(feature)[0]

       
        if nearest_distance <= DISTANCE_THRESHOLD:
            match = roster_df[roster_df["Student_ID"] == predicted_id]
            if not match.empty:
                student_name = match.iloc[0]["Name"]
                label = f"{student_name} | PRESENT"
                color = (40, 200, 90)

                if predicted_id not in present_students:
                    present_students[predicted_id] = datetime.now().strftime("%H:%M:%S")
                    refresh_session_table()
            else:
                label = "UNKNOWN"
                color = (30, 50, 230)
        else:
            label = "UNKNOWN"
            color = (30, 50, 230)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(
            frame, label, (x, max(25, y-10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = tk.PhotoImage(data=cv2.imencode(".png", rgb)[1].tobytes())
    current_frame_photo = image
    camera_label.configure(image=image, text="")

    root.after(20, update_camera_frame)


def refresh_session_table():
    for item in session_table.get_children():
        session_table.delete(item)

    for _, row in roster_df.iterrows():
        sid = row["Student_ID"]
        name = row["Name"]
        if sid in present_students:
            status = "PRESENT"
            marked_time = present_students[sid]
        else:
            status = "NOT DETECTED"
            marked_time = "--"

        session_table.insert(
            "", "end", values=(sid, name, status, marked_time),
            tags=(status,)
        )


def stop_attendance_session():
    global camera, camera_running, session_active, current_frame_photo

    if not session_active:
        return

    camera_running = False
    session_active = False

    if camera is not None:
        camera.release()
        camera = None

    camera_label.configure(image="", text="Camera stopped")
    current_frame_photo = None
    cv2.destroyAllWindows()

   
    rows = []
    for _, student in roster_df.iterrows():
        sid = student["Student_ID"]
        name = student["Name"]
        is_present = sid in present_students

        rows.append({
            "Session_ID": session_id,
            "Student_ID": sid,
            "Name": name,
            "Date": session_date,
            "Time": present_students.get(sid, ""),
            "Status": "PRESENT" if is_present else "ABSENT"
        })

    new_df = pd.DataFrame(rows)

    try:
        if os.path.exists(EXCEL_FILE):
            old_df = pd.read_excel(EXCEL_FILE)
            final_df = pd.concat([old_df, new_df], ignore_index=True)
        else:
            final_df = new_df

        final_df.to_excel(EXCEL_FILE, index=False)
    except PermissionError:
        messagebox.showerror(
            "Excel file is open",
            "Please close attendance.xlsx in Excel and click STOP & SAVE again."
        )
        
        start_button.configure(state="normal")
        stop_button.configure(state="disabled")
        status_var.set("Attendance was not saved. Close Excel and try again.")
        return
    except Exception as error:
        messagebox.showerror("Save error", f"Could not save Excel file.\n\n{error}")
        start_button.configure(state="normal")
        stop_button.configure(state="disabled")
        status_var.set("Attendance save failed.")
        return

    start_button.configure(state="normal")
    stop_button.configure(state="disabled")

    refresh_session_table()

    total = len(roster_df)
    present_count = len(present_students)
    absent_count = total - present_count

    status_var.set(
        f"Session saved | Present: {present_count} | Absent: {absent_count}"
    )

    messagebox.showinfo(
        "Attendance saved",
        f"Session completed.\n\nTotal students: {total}\n"
        f"Present: {present_count}\nAbsent: {absent_count}\n\n"
        f"Excel saved here:\n{EXCEL_FILE}"
    )


def view_excel():
    if not os.path.exists(EXCEL_FILE):
        messagebox.showinfo("No records", "No attendance session has been saved yet.")
        return
    try:
        os.startfile(EXCEL_FILE)  # Windows
    except Exception:
        messagebox.showinfo("Excel file", f"Attendance file: {os.path.abspath(EXCEL_FILE)}")



root = tk.Tk()
root.title(APP_TITLE)
root.geometry("1180x780")
root.minsize(1050, 700)
root.configure(bg="#0b1220")

style = ttk.Style()
style.theme_use("clam")
style.configure(
    "Treeview",
    background="#172235",
    foreground="#f3f4f6",
    fieldbackground="#172235",
    rowheight=28,
    borderwidth=0
)
style.configure(
    "Treeview.Heading",
    background="#26364f",
    foreground="white",
    font=("Segoe UI", 10, "bold")
)
style.map("Treeview", background=[("selected", "#2563eb")])


header = tk.Frame(root, bg="#111c2e", height=82)
header.pack(fill="x")
header.pack_propagate(False)

tk.Label(
    header, text="SMARTATTEND",
    font=("Segoe UI", 22, "bold"),
    bg="#111c2e", fg="#ffffff"
).pack(side="left", padx=25, pady=18)

tk.Label(
    header, text="AI FACE RECOGNITION  |  ATTENDANCE MANAGEMENT",
    font=("Segoe UI", 10),
    bg="#111c2e", fg="#8ea5c5"
).pack(side="left", padx=12, pady=25)

main = tk.Frame(root, bg="#0b1220")
main.pack(fill="both", expand=True, padx=18, pady=16)

left = tk.Frame(main, bg="#111c2e", width=390)
left.pack(side="left", fill="y", padx=(0, 14))
left.pack_propagate(False)

right = tk.Frame(main, bg="#0b1220")
right.pack(side="left", fill="both", expand=True)

tk.Label(
    left, text="STUDENT REGISTRATION",
    font=("Segoe UI", 12, "bold"),
    bg="#111c2e", fg="white"
).pack(anchor="w", padx=18, pady=(18, 8))

name_entry = tk.Entry(
    left, font=("Segoe UI", 11),
    bg="#1c2b42", fg="white",
    insertbackground="white", relief="flat"
)
name_entry.pack(fill="x", padx=18, ipady=9)

tk.Button(
    left, text="Add New Student",
    command=add_student,
    bg="#2563eb", fg="white",
    activebackground="#1d4ed8",
    relief="flat", font=("Segoe UI", 10, "bold"),
    cursor="hand2"
).pack(fill="x", padx=18, pady=8, ipady=7)

tk.Button(
    left, text="Capture Selected Student Face",
    command=capture_student_faces,
    bg="#334766", fg="white",
    activebackground="#405a80",
    relief="flat", font=("Segoe UI", 10, "bold"),
    cursor="hand2"
).pack(fill="x", padx=18, pady=(0, 12), ipady=7)

tk.Label(
    left, text="REGISTERED STUDENTS",
    font=("Segoe UI", 10, "bold"),
    bg="#111c2e", fg="#9fb3cc"
).pack(anchor="w", padx=18, pady=(8, 5))

roster_table = ttk.Treeview(
    left, columns=("ID", "Name", "Images", "Dataset"),
    show="headings", height=10
)
for col, width in [("ID", 52), ("Name", 130), ("Images", 55), ("Dataset", 105)]:
    roster_table.heading(col, text=col)
    roster_table.column(col, width=width, anchor="center")
roster_table.pack(fill="x", padx=12)

tk.Label(
    left, text="MACHINE LEARNING",
    font=("Segoe UI", 10, "bold"),
    bg="#111c2e", fg="#9fb3cc"
).pack(anchor="w", padx=18, pady=(16, 5))

tk.Button(
    left, text="Train & Compare ML Models",
    command=train_and_evaluate,
    bg="#7c3aed", fg="white",
    activebackground="#6d28d9",
    relief="flat", font=("Segoe UI", 10, "bold"),
    cursor="hand2"
).pack(fill="x", padx=18, pady=5, ipady=8)

tk.Button(
    left, text="Open Excel Attendance",
    command=view_excel,
    bg="#087f5b", fg="white",
    activebackground="#066649",
    relief="flat", font=("Segoe UI", 10, "bold"),
    cursor="hand2"
).pack(fill="x", padx=18, pady=5, ipady=8)


camera_panel = tk.Frame(right, bg="#111c2e")
camera_panel.pack(fill="both", expand=True)

tk.Label(
    camera_panel, text="LIVE RECOGNITION CAMERA",
    font=("Segoe UI", 12, "bold"),
    bg="#111c2e", fg="white"
).pack(anchor="w", padx=15, pady=12)

camera_label = tk.Label(
    camera_panel,
    text="Camera is idle\n\nStart an attendance session to begin face recognition.",
    font=("Segoe UI", 12),
    bg="#080e18", fg="#9fb3cc",
    width=70, height=13
)
camera_label.pack(fill="both", expand=True, padx=15, pady=(0, 12))

controls = tk.Frame(camera_panel, bg="#111c2e")
controls.pack(fill="x", padx=15, pady=(0, 12))

start_button = tk.Button(
    controls, text="START ATTENDANCE SESSION",
    command=start_attendance_session,
    bg="#16a34a", fg="white",
    activebackground="#15803d",
    relief="flat", font=("Segoe UI", 10, "bold"),
    cursor="hand2"
)
start_button.pack(side="left", fill="x", expand=True, ipady=10, padx=(0, 6))

stop_button = tk.Button(
    controls, text="STOP & SAVE PRESENT / ABSENT",
    command=stop_attendance_session,
    bg="#dc2626", fg="white",
    activebackground="#b91c1c",
    relief="flat", font=("Segoe UI", 10, "bold"),
    cursor="hand2",
    state="disabled"
)
stop_button.pack(side="left", fill="x", expand=True, ipady=10, padx=(6, 0))

# Session attendance table
tk.Label(
    right, text="CURRENT SESSION ATTENDANCE",
    font=("Segoe UI", 11, "bold"),
    bg="#0b1220", fg="white"
).pack(anchor="w", pady=(14, 6))

session_table = ttk.Treeview(
    right,
    columns=("ID", "Name", "Status", "Time"),
    show="headings",
    height=7
)
for col, width in [("ID", 75), ("Name", 220), ("Status", 140), ("Time", 100)]:
    session_table.heading(col, text=col)
    session_table.column(col, width=width, anchor="center")

session_table.tag_configure("PRESENT", foreground="#4ade80")
session_table.tag_configure("NOT DETECTED", foreground="#fbbf24")
session_table.pack(fill="x")


status_var = tk.StringVar(value="Ready. Add your students, capture their faces, then train the models.")
footer = tk.Label(
    root, textvariable=status_var,
    font=("Segoe UI", 10),
    bg="#172235", fg="#cbd5e1",
    anchor="w", padx=18, pady=9
)
footer.pack(fill="x")

refresh_roster_table()
refresh_session_table()

def on_close():
    global camera_running, session_active, camera
    camera_running = False
    session_active = False
    if camera is not None:
        camera.release()
    cv2.destroyAllWindows()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)
root.mainloop()
