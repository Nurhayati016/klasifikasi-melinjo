%%writefile /content/app.py
from datetime import datetime
import os
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

KELAS = ["Mentah", "Setengah_matang", "Matang"]
IMG_SIZE = (160, 160)
KANDIDAT_MODEL = [
    "/content/model_melinjo_finetune_final.keras",
    "/content/drive/MyDrive/Tugas_Besar/model_melinjo_finetune_final.keras",
    "model_melinjo_finetune_final.keras",
]

TIM_PENGEMBANG = [
    ("Nurhayati", "Ketua / AI Engineer, Aplikasi Web, Laporan & Dataset"),
    ("Alfisyahrina", "Presentasi (PPT)"),
    ("Dina Akmalia", "Poster"),
    ("Munira", "Dokumentasi & Dukungan Tim"),
]

TEMA_KELAS = {
    "Mentah": {"warna": "#15803d", "latar": "#dcfce7", "batas": "#86efac", "label": "Mentah", "catatan": "Kulit hijau segar, tekstur keras."},
    "Setengah_matang": {"warna": "#b45309", "latar": "#fef3c7", "batas": "#fcd34d", "label": "Setengah Matang", "catatan": "Warna transisi kuning/jingga/kemerahan sebagian."},
    "Matang": {"warna": "#b91c1c", "latar": "#fee2e2", "batas": "#fca5a5", "label": "Matang", "catatan": "Merah pekat atau oranye tua, siap panen/diolah."},
}

st.set_page_config(page_title="Klasifikasi Kematangan Melinjo", page_icon="🌿", layout="wide")

@st.cache_resource
def muat_model():
    for path in KANDIDAT_MODEL:
        if os.path.exists(path):
            return tf.keras.models.load_model(path), path
    raise FileNotFoundError("File model_melinjo_finetune_final.keras tidak ditemukan.")

def prediksi_gambar(model, img: Image.Image):
    rgb = img.convert("RGB").resize(IMG_SIZE)
    arr = preprocess_input(np.array(rgb, dtype=np.float32))
    arr = np.expand_dims(arr, axis=0)
    mentah = model.predict(arr, verbose=0)[0].astype(np.float64)
    total = float(np.sum(mentah))
    probs = mentah / total if total > 0 else np.ones(len(KELAS)) / len(KELAS)
    idx = int(np.argmax(probs))
    return KELAS[idx], float(probs[idx]) * 100.0, probs

if "riwayat" not in st.session_state:
    st.session_state.riwayat = []

with st.sidebar:
    st.markdown("### Informasi Model")
    st.write("Arsitektur: MobileNetV2 (Fine-Tuned)")
    st.write("Input: `160 x 160 x 3`")
    st.write("Kelas: `Mentah`, `Setengah_matang`, `Matang`")
    ambang = st.slider("Ambang Keyakinan (%)", 40, 95, 70, 5)
    tampilkan_grafik = st.checkbox("Tampilkan Grafik Probabilitas", value=True)
    if st.button("Hapus Riwayat", use_container_width=True):
        st.session_state.riwayat = []
        st.rerun()
    st.divider()
    st.markdown("### Tim Pengembang")
    for nama, peran in TIM_PENGEMBANG:
        st.markdown(f"- **{nama}** — {peran}")

st.title("🌿 Klasifikasi Kematangan Buah Melinjo")
st.caption("Unggah foto buah melinjo untuk memprediksi tingkat kematangan secara otomatis.")

try:
    model, model_path = muat_model()
    st.caption(f"Model aktif: `{model_path}`")
except Exception as exc:
    st.error(str(exc))
    st.stop()

tab_prediksi, tab_panduan, tab_riwayat = st.tabs(["Prediksi Gambar", "Panduan & Ciri Kelas", "Riwayat & CSV"])

with tab_prediksi:
    file_unggah = st.file_uploader("Unggah foto melinjo", type=["jpg", "jpeg", "png", "webp"])
    if file_unggah is not None:
        img = Image.open(file_unggah)
        k1, k2 = st.columns([1, 1.15], gap="large")
        with k1:
            st.image(img, caption=file_unggah.name, use_container_width=True)
        with k2:
            if st.button("Prediksi Kematangan", type="primary", use_container_width=True):
                label, yakin, probs = prediksi_gambar(model, img)
                tema = TEMA_KELAS[label]
                st.success(f"Hasil: **{label}** ({yakin:.2f}%) — {tema['catatan']}")
                if yakin < ambang:
                    st.warning(f"Keyakinan di bawah ambang {ambang}%. Coba foto ulang dengan cahaya merata.")
                for i, k in enumerate(KELAS):
                    p = float(probs[i]) * 100.0
                    st.write(f"**{k}**: {p:.2f}%")
                    st.progress(min(max(p / 100.0, 0.0), 1.0))
                if tampilkan_grafik:
                    df_p = pd.DataFrame({"Kelas": KELAS, "Probabilitas (%)": [round(float(x)*100, 2) for x in probs]})
                    st.bar_chart(df_p.set_index("Kelas"))
                st.session_state.riwayat.append({
                    "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "file": file_unggah.name,
                    "prediksi": label,
                    "keyakinan_pct": round(yakin, 2),
                })

with tab_panduan:
    st.subheader("Panduan Penggunaan & Ciri Kematangan")
    st.markdown(
        """
        - **Pencahayaan:** Gunakan cahaya terang dan merata; hindari bayangan tajam.
        - **Posisi:** Fokuskan objek melinjo di tengah frame tanpa latar belakang terlalu ramai.
        - **Mentah:** Hijau segar, kulit kencang.
        - **Setengah_matang:** Transisi kuning/jingga/kemerahan.
        - **Matang:** Merah pekat atau oranye tua.
        """
    )

with tab_riwayat:
    if not st.session_state.riwayat:
        st.info("Belum ada prediksi di sesi ini.")
    else:
        df_r = pd.DataFrame(st.session_state.riwayat)
        st.dataframe(df_r, use_container_width=True)
        st.download_button("Unduh CSV", df_r.to_csv(index=False).encode("utf-8"), "riwayat_prediksi_melinjo.csv", "text/csv")
