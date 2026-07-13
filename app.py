import os
import numpy as np
import tensorflow as tf
import joblib
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.densenet import preprocess_input
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
import base64
app = Flask(__name__)

# Konfigurasi folder
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ==========================================
# MEMUAT MODEL (Dijalankan sekali saat start)
# ==========================================
print("Memuat model DenseNet-201 dan SVM...")
KERAS_MODEL_PATH = os.path.join('Model', 'model_fold_5.keras')
SVM_MODEL_PATH = os.path.join('Model', 'svm_fold_5.joblib')

# Muat model Keras dan potong untuk Feature Extractor
full_model = tf.keras.models.load_model(KERAS_MODEL_PATH)
target_layer = full_model.layers[-2]
feature_extractor = tf.keras.Model(inputs=full_model.input, outputs=target_layer.output)

# Muat model SVM
svm_model = joblib.load(SVM_MODEL_PATH)
print("Model berhasil dimuat!")
# ==========================================

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_image(img_path):
    # Tahap Preprocessing Gambar
    target_size = (224, 224)
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array_expanded = np.expand_dims(img_array, axis=0)
    img_preprocessed = preprocess_input(img_array_expanded)
    
    # Ekstraksi Fitur dengan DenseNet-201
    features = feature_extractor.predict(img_preprocessed)
    
    # Klasifikasi dengan SVM
    svm_prediction = svm_model.predict(features)[0]
    
    # Mapping Hasil
    kelas_prediksi = "ALL (Leukemia)" if svm_prediction == 1 else "HEM (Normal)"
    return kelas_prediksi

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        print("\n--- [DEBUG] Menerima request POST ---")
        
        if 'file' not in request.files:
            print("[DEBUG] Error: Tidak ada 'file' di request. Pastikan HTML memiliki enctype='multipart/form-data'.")
            return redirect(request.url)
        
        file = request.files['file']
        print(f"[DEBUG] Nama file yang diunggah: '{file.filename}'")
        
        if file.filename == '':
            print("[DEBUG] Error: Nama file kosong. Anda mungkin mengklik submit tanpa memilih gambar.")
            return redirect(request.url)
            
        if file and allowed_file(file.filename):
            print("[DEBUG] File valid. Menyimpan file dan memulai prediksi...")
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Panggil fungsi prediksi
            hasil_prediksi = predict_image(filepath)
            print(f"[DEBUG] Prediksi selesai: {hasil_prediksi}")
            
            return render_template('index.html', filename=filename, hasil=hasil_prediksi)
        else:
            print(f"[DEBUG] Error: Ekstensi file ditolak! File '{file.filename}' tidak ada dalam {ALLOWED_EXTENSIONS}.")
            
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)