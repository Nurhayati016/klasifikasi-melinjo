
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Konfigurasi halaman
st.set_page_config(
    page_title="Klasifikasi Kematangan Melinjo",
    page_icon="🌿",
    layout="centered"
)

# Daftar kelas
kelas = ['Mentah', 'Setengah_matang', 'Matang']

# Lokasi model
PATH_MODEL = 'model_melinjo_finetune_final.keras'

# Memuat model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(PATH_MODEL)

model = load_model()

# Judul aplikasi
st.title("🌿 Klasifikasi Kematangan Buah Melinjo")

st.write(
    "Aplikasi ini digunakan untuk mengklasifikasikan "
    "tingkat kematangan buah melinjo menggunakan "
    "metode Transfer Learning MobileNetV2."
)

st.divider()

# Upload gambar
file_gambar = st.file_uploader(
    "Unggah gambar buah melinjo",
    type=["jpg", "jpeg", "png"]
)

if file_gambar is not None:

    # Membaca gambar
    gambar = Image.open(file_gambar).convert("RGB")

    st.image(
        gambar,
        caption="Gambar buah melinjo",
        use_container_width=True
    )

    if st.button("Prediksi Kematangan"):

        # Mengubah ukuran gambar
        gambar_resize = gambar.resize((160, 160))

        # Mengubah gambar menjadi array
        gambar_array = np.array(gambar_resize)

        # Preprocessing MobileNetV2
        gambar_array = preprocess_input(
            gambar_array.astype(np.float32)
        )

        # Menambahkan dimensi batch
        gambar_array = np.expand_dims(
            gambar_array,
            axis=0
        )

        # Prediksi
        hasil = model.predict(gambar_array, verbose=0)

        # Mengambil kelas dengan probabilitas tertinggi
        indeks = np.argmax(hasil[0])
        nama_kelas = kelas[indeks]
        keyakinan = float(hasil[0][indeks]) * 100

        st.divider()

        st.subheader("Hasil Prediksi")

        st.success(f"Hasil klasifikasi: {nama_kelas}")

        st.metric(
            "Tingkat Keyakinan Model",
            f"{keyakinan:.2f}%"
        )

        st.write("Persentase setiap kelas:")

        for i, nama in enumerate(kelas):
            persentase = float(hasil[0][i]) * 100

            st.write(f"{nama}: {persentase:.2f}%")
            st.progress(persentase / 100)

else:
    st.info("Silakan unggah foto buah melinjo terlebih dahulu.")
