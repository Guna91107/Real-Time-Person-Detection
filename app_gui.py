import cv2
import os
import datetime
import threading
import time
from ultralytics import YOLO
import tkinter as tk
from tkinter import Label, Button, messagebox
from PIL import Image, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
from collections import deque
import numpy as np
from reportlab.pdfgen import canvas as pdfcanvas

os.makedirs("reports", exist_ok=True)

yolo = YOLO("yolov8n.pt")

age_net = cv2.dnn.readNetFromCaffe("age_deploy.prototxt","age_net.caffemodel")
gender_net = cv2.dnn.readNetFromCaffe("gender_deploy.prototxt","gender_net.caffemodel")

face_net = cv2.dnn.readNetFromCaffe(
    "deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel"
)

AGE_LIST = ['(0-2)','(4-6)','(8-12)','(15-20)','(21-30)',
            '(31-40)','(41-50)','(51-60)','60+']

GENDER_LIST = ['Male','Female']

cap = None
running = False

max_persons = 0
current_persons = 0

student_counts = deque(maxlen=500)

monitor_start_time = None

frame_count = 0
detection_interval = 3

gender_counts = {"Male":0,"Female":0}
age_counts = {age:0 for age in AGE_LIST}

tracked_people = {}
counted_ids = set()
next_person_id = 0

def get_center(x1,y1,x2,y2):
    return int((x1+x2)/2), int((y1+y2)/2)

def predict_age_gender(face):

    blob = cv2.dnn.blobFromImage(face,1.0,(227,227),
                                 (78.426,87.768,114.895),
                                 swapRB=False)

    age_net.setInput(blob)
    age_preds = age_net.forward()
    age = AGE_LIST[age_preds[0].argmax()]

    gender_net.setInput(blob)
    gender_preds = gender_net.forward()
    gender = GENDER_LIST[gender_preds[0].argmax()]

    return age, gender

root = tk.Tk()
root.title("AI CCTV Monitoring System")
root.geometry("1000x800")

title = Label(root,
              text="AI CCTV Monitoring System with Age & Gender Detection",
              font=("Helvetica",20,"bold"))
title.pack(pady=10)

video_label = Label(root)
video_label.pack()

count_label = Label(root,
                    text="Persons: 0",
                    font=("Helvetica",16,"bold"))
count_label.pack(pady=10)

fig, ax = plt.subplots(figsize=(7,3))
ax.set_title("Live Person Count")

line, = ax.plot([],[],color="green")

canvas_graph = FigureCanvasTkAgg(fig, master=root)
canvas_graph.get_tk_widget().pack()

def update_graph():

    if running:

        line.set_xdata(range(len(student_counts)))
        line.set_ydata(list(student_counts))

        ax.relim()
        ax.autoscale_view()

        canvas_graph.draw()

        root.after(1000, update_graph)

def start_monitoring():

    global cap, running, monitor_start_time

    if running:
        return

    running = True
    monitor_start_time = time.time()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        messagebox.showerror("Camera Error","Camera not accessible")
        running=False
        return

    threading.Thread(target=process_video,daemon=True).start()

    update_graph()

def stop_monitoring():

    global running

    running=False

    if cap:
        cap.release()

    save_report()

def save_report():

    now = datetime.datetime.now()

    duration = round(time.time()-monitor_start_time,2)

    avg = sum(student_counts)/len(student_counts) if student_counts else 0

    graph_path="reports/graph.png"

    plt.figure()
    plt.plot(list(student_counts))
    plt.title("Person Count Over Time")
    plt.savefig(graph_path)
    plt.close()

    file=f"reports/report_{now.strftime('%Y-%m-%d_%H-%M-%S')}.pdf"

    c=pdfcanvas.Canvas(file)

    y=800

    c.drawString(50,y,"AI CCTV Monitoring Report")
    y-=40

    c.drawString(50,y,f"Duration: {duration} seconds")
    y-=20

    c.drawString(50,y,f"Max Persons: {max_persons}")
    y-=20

    c.drawString(50,y,f"Average Persons: {avg:.2f}")
    y-=40

    c.drawString(50,y,"Gender Distribution")
    y-=20

    for g,count in gender_counts.items():
        c.drawString(70,y,f"{g}: {count}")
        y-=20

    y-=20
    c.drawString(50,y,"Age Distribution")
    y-=20

    for age,count in age_counts.items():
        c.drawString(70,y,f"{age}: {count}")
        y-=20

    y-=40

    c.drawImage(graph_path,50,y-200,width=500,height=200)

    c.save()

    messagebox.showinfo("Report Saved",file)

def process_video():

    global frame_count,current_persons,max_persons,next_person_id

    while running and cap.isOpened():

        ret,frame=cap.read()

        if not ret:
            break

        frame_count+=1
        matched_id=None

        if frame_count%detection_interval==0:

            current_persons=0

            results=yolo(frame,conf=0.3,verbose=False)

            for r in results:
                for box in r.boxes:

                    cls=int(box.cls[0].cpu().numpy())
                    label=yolo.names[cls]

                    if label=="person":

                        x1,y1,x2,y2=box.xyxy[0].cpu().numpy().astype(int)

                        cx,cy=get_center(x1,y1,x2,y2)

                        for pid,(px,py) in tracked_people.items():

                            if np.sqrt((cx-px)**2+(cy-py)**2)<50:
                                matched_id=pid
                                break

                        if matched_id is None:
                            matched_id=next_person_id
                            next_person_id+=1

                        tracked_people[matched_id]=(cx,cy)

                        current_persons+=1

                        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

                        cv2.putText(frame,f"ID {matched_id}",
                                    (x1,y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6,(0,255,255),2)

        (h,w)=frame.shape[:2]

        blob=cv2.dnn.blobFromImage(frame,1.0,(300,300),
                                   (104.0,177.0,123.0))

        face_net.setInput(blob)
        detections=face_net.forward()

        for i in range(detections.shape[2]):

            confidence=detections[0,0,i,2]

            if confidence>0.5:

                box=detections[0,0,i,3:7]*np.array([w,h,w,h])
                (x1,y1,x2,y2)=box.astype(int)

                face=frame[y1:y2,x1:x2]

                if face.size==0:
                    continue

                face=cv2.resize(face,(227,227))

                age,gender=predict_age_gender(face)

                if matched_id is not None and matched_id not in counted_ids:

                    gender_counts[gender]+=1
                    age_counts[age]+=1
                    counted_ids.add(matched_id)

                cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)

                cv2.putText(frame,f"{gender},{age}",
                            (x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,(255,255,0),2)

        max_persons=max(max_persons,current_persons)

        student_counts.append(current_persons)

        frame_rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        img=Image.fromarray(frame_rgb)
        imgtk=ImageTk.PhotoImage(img)

        video_label.imgtk=imgtk
        video_label.configure(image=imgtk)

        count_label.config(text=f"Persons: {current_persons}")

Button(root,text="Start Monitoring",command=start_monitoring).pack(pady=10)
Button(root,text="Stop Monitoring",command=stop_monitoring).pack(pady=10)
Button(root,text="Save Report",command=save_report).pack(pady=10)

def on_close():
    stop_monitoring()
    root.destroy()

root.protocol("WM_DELETE_WINDOW",on_close)

root.mainloop()