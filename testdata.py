import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pyttsx3
import os
import pickle
import pygame
import random
import csv
from datetime import datetime
import matplotlib.pyplot as plt
from collections import Counter
from PIL import Image, ImageTk,ImageDraw

# Initialize pygame mixer for music
pygame.mixer.init()

# Load the pre-trained model
model = load_model('model_file.h5')

# Load the face detection model
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Emotion labels
labels_dict = {0: 'Angry', 1: 'Disgust', 2: 'Fear', 3: 'Happy', 4: 'Neutral', 5: 'Sad', 6: 'Surprise'}

# Path to store authorized user data
user_data_path = 'authorized_users.pkl'
emotion_history_file = 'emotion_history.csv'

# Initialize the speech engine
engine = pyttsx3.init()

# Conversational responses for each emotion
emotion_responses = {
    'Happy': [
        "You look happy today! What's making you smile?",
        "It's great to see you smiling! What’s the good news?",
        "You're in a good mood today! Keep it up!"
    ],
    'Sad': [
        "I'm sorry to see that you're feeling down. Is there anything you'd like to talk about?",
        "It looks like something is bothering you. Want to chat about it?",
        "I hope things get better for you soon. Do you want to talk?"
    ],
    'Angry': [
        "It seems like something's bothering you. Do you want to share?",
        "You look upset. Would you like to vent about it?",
        "Anger is a strong emotion. Let's talk it out."
    ],
    'Surprise': [
        "You look surprised! What caught you off guard?",
        "Something unexpected happened, didn't it?",
        "That look of surprise is telling! What’s going on?"
    ],
    'Disgust': [
        "Something's clearly not sitting well with you. Want to tell me about it?",
        "You look displeased. What's bothering you?",
        "I see that you're not pleased. What happened?"
    ],
    'Fear': [
        "You seem a bit fearful. Is everything okay?",
        "It looks like something has you worried. Want to talk?",
        "Fear can be tough to handle. Do you want to share your thoughts?"
    ],
    'Neutral': [
        "You seem calm and collected. How are you feeling today?",
        "You look relaxed. How's your day going?",
        "You're looking composed. What's on your mind?"
    ]
}

# Dictionary to map emotions to specific music files
emotion_music = {
    'Happy': 'happy_song.mp3',
    'Sad': 'sad_song.mp3',
    'Angry': 'angry_song.mp3',
    'Surprise': 'surprise_song.mp3',
    'Disgust': 'disgust_song.mp3',
    'Fear': 'fear_song.mp3',
    'Neutral': 'neutral_song.mp3'
}

# Initialize user database
if os.path.exists(user_data_path):
    with open(user_data_path, 'rb') as file:
        users_db = pickle.load(file)
else:
    users_db = {}

# Initialize emotion history
if not os.path.exists(emotion_history_file):
    with open(emotion_history_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Username', 'Timestamp', 'Emotion'])

# Global variable for the stop button
stop_button = None

# Function to log emotion history
def log_emotion(username, emotion):
    if not username:
        return  # Skip logging if no user is logged in
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(emotion_history_file, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([username, timestamp, emotion])

# Function to play music based on emotion if the user consents
def play_music(emotion, main_frame):
    global stop_button

    music_file = emotion_music.get(emotion, None)
    if music_file:
        # Ask user if they want to play music
        user_input = messagebox.askyesno("Play Music", f"Do you want to hear a song?")
        
        if user_input:  # If user agrees to play music
            pygame.mixer.music.stop()  # Stop any currently playing music
            
            # Load and play the music
            pygame.mixer.music.load(music_file)
            pygame.mixer.music.play()

            # Remove any previous stop button if exists
            if stop_button and stop_button.winfo_exists():
                stop_button.destroy()

            # Create and pack the stop button
            stop_button = tk.Button(
                main_frame,  # Use the passed main_frame
                text="Stop Music",
                command=stop_music
            )
            stop_button.pack(pady=10)


# Function to stop the music and remove the stop button
def stop_music():
    global stop_button
    pygame.mixer.music.stop()  # Stop the music

    # Destroy the stop button if it exists
    if stop_button and stop_button.winfo_exists():
        stop_button.destroy()


# Function to generate a conversational response based on the detected emotion
def speak_emotion(label, username, main_frame):
    response = random.choice(emotion_responses[label])
    engine.say(response)
    engine.runAndWait()
    play_music(label, main_frame)


# Mental Health Tips
def show_tips(emotion):
    tips = {
        'Happy': "Keep spreading positivity!",
        'Sad': "It's okay to feel sad. Take a deep breath or talk to someone.",
        'Angry': "Anger can be overwhelming. Try deep breaths.",
        'Surprise': "Embrace the unexpected! It often leads to opportunities.",
        'Disgust': "Consider expressing your feelings constructively.",
        'Fear': "Face your fears step by step. Seek support if needed.",
        'Neutral': "You seem calm. Reflect or plan something productive.",
    }
    tip = tips.get(emotion, "Stay positive!")
    messagebox.showinfo("Mental Health Tip", tip)

# Sign Up Function
def sign_up(username, password):
    if username in users_db:
        messagebox.showwarning("Sign Up", "Username already exists!")
    else:
        users_db[username] = password
        with open(user_data_path, 'wb') as file:
            pickle.dump(users_db, file)
        messagebox.showinfo("Sign Up", "Account created successfully!")

# Log In Function
def log_in(username, password, switch_to_main_page):
    if username in users_db and users_db[username] == password:
        messagebox.showinfo("Log In", "Login successful!")
        switch_to_main_page(username)
    else:
        messagebox.showerror("Log In", "Invalid username or password!")

# Function to display emotion trends
def display_emotion_trends(username):
    if not os.path.exists(emotion_history_file):
        messagebox.showwarning("No Data", "No emotion history data available.")
        return

    # Read emotion history
    emotion_data = []
    with open(emotion_history_file, mode='r') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header
        for row in reader:
            if row[0] == username:
                emotion_data.append(row[2])

    if not emotion_data:
        messagebox.showwarning("No Data", "No emotion history available for this user.")
        return

    # Count emotion occurrences
    emotion_counts = Counter(emotion_data)
    emotions = list(emotion_counts.keys())
    counts = list(emotion_counts.values())

    # Plot emotion trends
    plt.figure(figsize=(10, 6))
    plt.bar(emotions, counts, color='skyblue')
    plt.title(f"Emotion Trends for {username}", fontsize=16)
    plt.xlabel("Emotions", fontsize=14)
    plt.ylabel("Frequency", fontsize=14)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

# GUI Application
class EmotionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Facial Emotion Detection")
        self.root.configure(bg="#008080")
        self.current_user = None

        # Frames for navigation
        self.sign_up_frame = self.create_sign_up_frame()
        self.log_in_frame = self.create_log_in_frame()
        self.main_frame = self.create_main_frame()

        # Show Log In Page by Default
        self.show_frame(self.log_in_frame)


    def create_sign_up_frame(self):
        frame = tk.Frame(self.root, bg="#90EE90", padx=20, pady=20)

        tk.Label(frame, text="Sign Up", font=("Helvetica", 20, "bold"), bg="#f0f8ff").pack(pady=10)
        tk.Label(frame, text="Username:", bg="#f0f8ff", font=("Helvetica", 12)).pack()
        username_entry = tk.Entry(frame, font=("Helvetica", 12))
        username_entry.pack(pady=5)

        tk.Label(frame, text="Password:", bg="#f0f8ff", font=("Helvetica", 12)).pack()
        password_entry = tk.Entry(frame, font=("Helvetica", 12), show="*")
        password_entry.pack(pady=5)

        tk.Button(frame, text="Sign Up", font=("Helvetica", 12),
                  command=lambda: sign_up(username_entry.get(), password_entry.get())).pack(pady=10)

        tk.Button(frame, text="Back to Log In", font=("Helvetica", 12),
                  command=lambda: self.show_frame(self.log_in_frame)).pack(pady=5)

        return frame

    def create_log_in_frame(self):
        frame = tk.Frame(self.root, bg="#90EE90", padx=20, pady=20)

        tk.Label(frame, text="Log In", font=("Comic Sans MS", 20, "bold"), bg="#90EE90").pack(pady=10)
        tk.Label(frame, text="Username:", bg="#90EE90", font=("Verdana", 12)).pack()
        username_entry = tk.Entry(frame, font=("Helvetica", 12))
        username_entry.pack(pady=5)

        tk.Label(frame, text="Password:", bg="#90EE90", font=("Helvetica", 12)).pack()
        password_entry = tk.Entry(frame, font=("Helvetica", 12), show="*")
        password_entry.pack(pady=5)

        tk.Button(frame, text="Log In", font=("Helvetica", 12),
                  command=lambda: log_in(username_entry.get(), password_entry.get(), self.switch_to_main_frame)).pack(pady=10)

        tk.Button(frame, text="Sign Up", font=("Helvetica", 12),
                  command=lambda: self.show_frame(self.sign_up_frame)).pack(pady=5)

        return frame

    def create_main_frame(self):
        frame = tk.Frame(self.root, bg="#90EE90", padx=20, pady=20)

        self.greeting_label = tk.Label(frame, text="", font=("Helvetica", 20, "bold"), bg="#90EE90")
        self.greeting_label.pack(pady=10)

        # Create buttons with consistent white styling
        button_style = {
            "bg": "white",
            "fg": "black",
            "activebackground": "white",
            "activeforeground": "black",
            "relief": "raised",
            "borderwidth": 2
        }

        self.load_image_button = tk.Button(
            frame,
            text="Load Image",
            font=("Helvetica", 14),
            command=self.load_image,
            **button_style
        )
        self.load_image_button.pack(pady=10)

        self.view_trends_button = tk.Button(
            frame,
            text="View Trends",
            font=("Helvetica", 14),
            command=lambda: display_emotion_trends(self.current_user),
            **button_style
        )
        self.view_trends_button.pack(pady=10)

        self.view_history_button = tk.Button(
            frame,
            text="View Emotion History",
            font=("Helvetica", 12),
            command=self.view_emotion_history,
            **button_style
        )
        self.view_history_button.pack(pady=10)

        self.logout_button = tk.Button(
            frame,
            text="Log Out",
            font=("Helvetica", 12),
            command=self.log_out,
            **button_style
        )
        self.logout_button.pack(pady=10)

        return frame
    def change_background_color(self, emotion):
        # Define background colors for each emotion
        background_colors = {
            'Happy': "#FFFF99",  # Light Yellow
            'Sad': "#ADD8E6",    # Light Blue
            'Angry': "#FF6347",  # Tomato Red
            'Surprise': "#9370DB",  # Purple
            'Disgust': "#98FB98",  # Pale Green
            'Fear': "#D3D3D3",   # Light Gray
            'Neutral': "#FFFFFF"  # White
        }

        # Get background color for the current emotion
        bg_color = background_colors.get(emotion, "#FFFFFF")

        # Update only the frame and label background
        self.main_frame.config(bg=bg_color)
        self.greeting_label.config(bg=bg_color)

        # Ensure buttons stay white with black text
        for button in [self.load_image_button, self.view_trends_button, 
                      self.view_history_button, self.logout_button]:
            button.config(bg="white", fg="black")

        # Update the GUI immediately
        self.root.update_idletasks()

    def show_frame(self, frame):
        frame.pack(fill="both", expand=True)
        for f in [self.sign_up_frame, self.log_in_frame, self.main_frame]:
            if f != frame:
                f.pack_forget()

    def switch_to_main_frame(self, username):
        self.current_user = username
        self.show_frame(self.main_frame)

    def load_image(self):
        engine.say("Please select an image for emotion detection.")
        engine.runAndWait()

        file_path = filedialog.askopenfilename(filetypes=[("Image Files", ".jpg;.png")])
        if file_path:
            engine.say("Processing the selected image. Please wait.")
            engine.runAndWait()

            self.process_image(file_path)

    def process_image(self, filepath):
        image = cv2.imread(filepath)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            messagebox.showwarning("No Face Detected", "No faces were detected in the image. Please try again with a different image.")
            return

        # Initialize a variable to store the detected emotion
        detected_emotion = None

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face, (48, 48))
            face_normalized = face_resized / 255.0
            face_reshaped = np.reshape(face_normalized, (1, 48, 48, 1))
            result = model.predict(face_reshaped)
            label_index = np.argmax(result)
            emotion = labels_dict[label_index]

            # Update the detected emotion (take the first detected face's emotion)
            if detected_emotion is None:
                detected_emotion = emotion

            # Draw rectangle and emotion text
            cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(image, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        # Display the image in the GUI
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        processed_image = Image.fromarray(image_rgb)
        img_tk = ImageTk.PhotoImage(processed_image.resize((400, 400)))
        
        # Update the label with the new image
        self.greeting_label.config(image=img_tk)
        self.greeting_label.image = img_tk

        # Force update of GUI
        self.root.update_idletasks()

        # Call change_background_color after updating the image
        if detected_emotion:
            self.update_ui_for_emotion(detected_emotion)
            log_emotion(self.current_user, detected_emotion)
            speak_emotion(detected_emotion, self.current_user, self.main_frame)
            show_tips(detected_emotion)

    def update_ui_for_emotion(self, emotion):
    #New method to handle all UI updates for emotion detection"""
    # Define background colors for each emotion
        background_colors = {
            'Happy': "#FFFF99",    # Light Yellow
            'Sad': "#ADD8E6",      # Light Blue
            'Angry': "#FF6347",    # Tomato Red
            'Surprise': "#9370DB",  # Purple
            'Disgust': "#98FB98",  # Pale Green
            'Fear': "#D3D3D3",     # Light Gray
            'Neutral': "#FFFFFF"    # White
        }

        # Get background color for the current emotion
        bg_color = background_colors.get(emotion, "#FFFFFF")

        # Update frame background
        self.main_frame.configure(bg=bg_color)
        
        # Update greeting label background
        self.greeting_label.configure(bg=bg_color)

        # Ensure all buttons are white with black text
        self.load_image_button.configure(bg="white", fg="black", activebackground="white", activeforeground="black")
        self.view_trends_button.configure(bg="white", fg="black", activebackground="white", activeforeground="black")
        self.view_history_button.configure(bg="white", fg="black", activebackground="white", activeforeground="black")
        self.logout_button.configure(bg="white", fg="black", activebackground="white", activeforeground="black")

        # Add relief and border to make buttons stand out
        for button in [self.load_image_button, self.view_trends_button, 
                    self.view_history_button, self.logout_button]:
            button.configure(relief="raised", borderwidth=2)

        # Force immediate update
        self.main_frame.update()
        self.root.update_idletasks()


    def view_emotion_history(self):
        if not self.current_user:
            messagebox.showwarning("Emotion History", "No user is currently logged in.")
            return

        history_window = tk.Toplevel(self.root)
        history_window.title("Emotion History")
        history_window.geometry("400x400")

        tk.Label(history_window, text=f"Emotion History for {self.current_user}", font=("Helvetica", 14, "bold")).pack(pady=10)

        rows = []
        with open(emotion_history_file, mode='r') as file:
            reader = csv.reader(file)
            rows = [row for row in reader if row[0] == self.current_user]

        if len(rows) <= 1:
            tk.Label(history_window, text="No history available.", font=("Helvetica", 12)).pack(pady=10)
        else:
            history_text = tk.Text(history_window, wrap=tk.WORD)
            for row in rows[1:]:
                history_text.insert(tk.END, f"{row[1]} - {row[2]}\n")
            history_text.pack(expand=True, fill=tk.BOTH)

    def log_out(self):
        pygame.mixer.music.stop()  # Stop any playing music
        self.current_user = None
        self.show_frame(self.log_in_frame)

    def change_background_color(self, emotion):
        # Define colors for each emotion based on psychological principles
        colors = {
            'Happy': "#FFFF99",  # Light Yellow for joy
            'Sad': "#ADD8E6",    # Light Blue for calm and sadness
            'Angry': "#FF6347",  # Tomato Red for anger
            'Surprise': "9370DB",  # Purple for surprise and excitement
            'Disgust': "#98FB98",  # Pale Green for disgust
            'Fear': "#D3D3D3",   # Light Gray for fear
            'Neutral': "#FFFFFF"  # White for neutrality
        }
        color = colors.get(emotion, "#FFFFFF")  # Default to white if emotion is unrecognized

        # Update the main frame's background color
        self.main_frame.config(bg=color)

        # Update child widget backgrounds for consistency
        for widget in self.main_frame.winfo_children():
            if isinstance(widget, tk.Label) or isinstance(widget, tk.Button):
                widget.config(bg=color)

        # Update the GUI immediately
        self.root.update_idletasks()

# Run the application
root = tk.Tk()
root.geometry("800x800")
app = EmotionApp(root)
root.mainloop()