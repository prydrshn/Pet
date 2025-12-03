# app.py
import os
import uuid
import numpy as np
from flask import Flask, request, redirect, url_for, render_template, flash
from werkzeug.utils import secure_filename
import librosa, librosa.display
import matplotlib.pyplot as plt
from simulate import PetDaemon
from model_utils import load_model, predict_from_file
from model_utils import topk_from_file
from inspect_model import check_is_fitted  # assuming this is used for model validation

from model_utils import topk_from_file
from simulate import PetDaemon   # import the daemon class
from tts_utils import speak_async

# config
UPLOAD_FOLDER = "uploads"
PLOT_FOLDER = os.path.join("static", "plots")
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'ogg', 'm4a'}
MIN_CONF = 0.40  # below this we treat as neutral for pet behavior

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = "replace-with-a-secret-key"

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in ALLOWED_EXTENSIONS

# ---------- Start the persistent pet daemon at module import time ----------
pet_daemon = PetDaemon()
pet_daemon.start()   # background thread with persistent PyBullet GUI
# ------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("upload.html")

@app.route("/upload", methods=["POST"])
def upload_file():
    if 'file' not in request.files:
        flash("No file part")
        return redirect(request.url)
    file = request.files['file']
    if file.filename == '':
        flash("No selected file")
        return redirect(request.url)
    if file and allowed_file(file.filename):
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        os.makedirs(PLOT_FOLDER, exist_ok=True)

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Model top-3 predictions
        try:
            top3 = topk_from_file(filepath, k=3)
        except Exception as e:
            flash("Model error: " + str(e))
            return redirect(url_for('index'))

        label, conf = top3[0]
        sim_label = label if conf >= MIN_CONF else "neutral"

        # Pet phrase mapping (same phrases used inside simulate.PetDaemon)
        phrases = {
            "happy": "hello there!",
            "sad": "I happy to see you... care to pet me?",
            "angry": "I would like to play with you!",
            "fearful": "Oh! Dont scare me!",
            "surprised": "Wow! What a surprise!",
            "neutral": "Hello there.",
            "calm": "I am calm and relaxed.",
            "disgust": "Hmm, I don't like that."
        }
        pet_phrase = phrases.get(sim_label, "Hello!")

        # TTS (non-blocking) announce the result on the web machine
        speak_async(pet_phrase)

        # Save mel-spectrogram image for display (optional)
        plot_name = None
        try:
            y_raw, sr_raw = librosa.load(filepath, sr=None, mono=True)
            y_raw, _ = librosa.effects.trim(y_raw, top_db=30)
            S = librosa.feature.melspectrogram(y=y_raw, sr=sr_raw, n_fft=2048, hop_length=512)
            Sdb = librosa.power_to_db(S, ref=np.max)
            plot_name = f"{uuid.uuid4().hex}.png"
            plot_path = os.path.join(PLOT_FOLDER, plot_name)
            plt.figure(figsize=(7,3))
            librosa.display.specshow(Sdb, sr=sr_raw, hop_length=512, x_axis='time', y_axis='mel')
            plt.colorbar(format='%+2.0f dB'); plt.title('Mel-spectrogram')
            plt.tight_layout()
            plt.savefig(plot_path, dpi=120)
            plt.close()
        except Exception as ex:
            print("Failed to save spectrogram:", ex)
            plot_name = None

        # Send mood to the persistent pet daemon (non-blocking)
        pet_daemon.send_mood(sim_label)

        # Render result and show pet_phrase in UI
        return render_template(
            "result.html",
            filename=filename,
            top=top3,
            label=label,
            conf=conf,
            plot_name=plot_name,
            pet_phrase=pet_phrase
        )
    else:
        flash("Invalid file type")
        return redirect(request.url)

if __name__ == "__main__":
    try:
        app.run(debug=True, port=5000)
    finally:
        # Attempt graceful shutdown of the pet daemon
        try:
            pet_daemon.stop()
        except Exception:
            pass
