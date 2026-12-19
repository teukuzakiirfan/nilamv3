import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = "model_nilam_cnn.keras"
IMG_SIZE = (224, 224)
# Urutan harus sama dengan class_names di notebook (alfabet)
CLASS_NAMES = ["nilam budok", "nilam sehat"]
THRESHOLD = 0.60  # di bawah ini hasil dianggap kurang yakin

INFO = {
    "nilam budok": {
        "judul": "Terindikasi Penyakit Budok",
        "level": "error",
        "penyebab": (
            "Jamur *Synchytrium pogostemonis* (parasit obligat, tular tanah). "
            "Menyerang daun, tangkai daun, dan batang, terutama bagian pucuk. "
            "Dikenal juga sebagai penyakit **karat palsu** karena gejalanya mirip karat tetapi tidak berspora."
        ),
        "gejala": [
            "Bintik/bercak mirip karat pada daun, tangkai, dan batang",
            "Pucuk dan daun muda terganggu, pertumbuhan tanaman terhambat",
            "Pada serangan berat produksi terna dan minyak nilam turun",
        ],
        "penanggulangan": [
            "**Sanitasi:** pangkas atau cabut bagian/tanaman yang bergejala, lalu musnahkan (bakar/kubur), jangan dijadikan bahan setek.",
            "**Benih sehat:** gunakan setek dari tanaman yang bebas gejala agar penyakit tidak menyebar ke lahan lain.",
            "**Hayati/nabati:** agensia hayati (rizobakteri, *Trichoderma*) atau pestisida nabati (campuran minyak mimba dan serai wangi ±0,5%).",
            "**Kimia (hanya jika serangan berat):** fungisida seperti benomil atau tembaga oksida sesuai dosis anjuran dan izin edar yang berlaku.",
            "**Budidaya:** perbaiki drainase dan jaga kebersihan lahan.",
        ],
        "langkah": [
            ("Segera (hari ini)", "Isolasi tanaman bergejala dan hentikan pengambilan setek dari tanaman tersebut."),
            ("Minggu ini", "Pangkas dan musnahkan bagian sakit, cek tanaman di sekitarnya, lalu terapkan pengendalian hayati/nabati."),
            ("Jangka panjang", "Pakai benih bersertifikat/sehat, pantau lahan rutin tiap minggu, dan jangan memindahkan tanah atau bibit dari lahan terinfeksi."),
        ],
    },
    "nilam sehat": {
        "judul": "Tanaman Nilam Sehat",
        "level": "success",
        "penyebab": "Tidak terdeteksi tanda penyakit budok pada foto ini.",
        "gejala": [
            "Daun hijau segar, tidak ada bercak atau bintik karat",
            "Tidak ada tanda gangguan pada daun maupun batang",
        ],
        "penanggulangan": [
            "**Pantau rutin:** periksa daun, pucuk, dan batang minimal seminggu sekali.",
            "**Sanitasi lahan:** bersihkan gulma dan sisa tanaman agar tidak jadi sumber penyakit.",
            "**Drainase baik:** hindari genangan air di sekitar akar.",
            "**Pemupukan berimbang** agar tanaman tahan terhadap serangan penyakit.",
        ],
        "langkah": [
            ("Rutin", "Ulangi pengecekan berkala dan foto ulang jika muncul bercak atau daun mulai layu."),
            ("Pencegahan", "Gunakan setek dari tanaman sehat dan hindari membawa tanah/bibit dari lahan yang pernah terserang."),
        ],
    },
}

st.set_page_config(page_title="Diagnosis Kesehatan Nilam Aceh", page_icon="🌿", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Plus Jakarta Sans', sans-serif; }
.stApp { background: radial-gradient(1200px 500px at 15% 0%, #FFFFFF 0%, #F6FAEF 55%, #E9F2D8 100%); }
.stApp::before { content:""; position:fixed; right:0; top:60px; width:340px; height:340px; z-index:0; pointer-events:none;
  background:url(data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAzNDAgMzQwIj48ZyBvcGFjaXR5PSIuNTUiPjxnIHRyYW5zZm9ybT0idHJhbnNsYXRlKDE1MCw0MCkgcm90YXRlKDI1KSBzY2FsZSgxLjYpIj48cGF0aCBkPSJNNTAgOTZDOCA3MiA2IDMwIDUwIDRjNDQgMjYgNDIgNjggMCA5MnoiIGZpbGw9IiNBNUQ2QTciLz48cGF0aCBkPSJNNTAgOTRWMjAiIHN0cm9rZT0iI0U4RjVFOSIgc3Ryb2tlLXdpZHRoPSIyIiBmaWxsPSJub25lIi8+PC9nPjxnIHRyYW5zZm9ybT0idHJhbnNsYXRlKDYwLDE4MCkgcm90YXRlKC0xMCkgc2NhbGUoMS4zKSI+PHBhdGggZD0iTTUwIDk2QzggNzIgNiAzMCA1MCA0YzQ0IDI2IDQyIDY4IDAgOTJ6IiBmaWxsPSIjQzVFMUE1Ii8+PHBhdGggZD0iTTUwIDk0VjIwIiBzdHJva2U9IiNGMUY4RTkiIHN0cm9rZS13aWR0aD0iMiIgZmlsbD0ibm9uZSIvPjwvZz48ZyB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxOTAsMjEwKSByb3RhdGUoNDApIHNjYWxlKDEuMikiPjxwYXRoIGQ9Ik01MCA5NkM4IDcyIDYgMzAgNTAgNGM0NCAyNiA0MiA2OCAwIDkyeiIgZmlsbD0iIzgxQzc4NCIvPjxwYXRoIGQ9Ik01MCA5NFYyMCIgc3Ryb2tlPSIjRThGNUU5IiBzdHJva2Utd2lkdGg9IjIiIGZpbGw9Im5vbmUiLz48L2c+PC9nPjwvc3ZnPg==) no-repeat right top / contain; }
.stApp::after { content:""; position:fixed; left:0; bottom:0; width:260px; height:300px; z-index:0; pointer-events:none;
  background:url(data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNjAgMzAwIj48ZyBvcGFjaXR5PSIuNiI+PGcgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTAsMTIwKSByb3RhdGUoLTMwKSBzY2FsZSgxLjQpIj48cGF0aCBkPSJNNTAgOTZDOCA3MiA2IDMwIDUwIDRjNDQgMjYgNDIgNjggMCA5MnoiIGZpbGw9IiM4MUM3ODQiLz48cGF0aCBkPSJNNTAgOTRWMjAiIHN0cm9rZT0iI0U4RjVFOSIgc3Ryb2tlLXdpZHRoPSIyIiBmaWxsPSJub25lIi8+PC9nPjxnIHRyYW5zZm9ybT0idHJhbnNsYXRlKDkwLDE1MCkgcm90YXRlKDEwKSBzY2FsZSgxLjIpIj48cGF0aCBkPSJNNTAgOTZDOCA3MiA2IDMwIDUwIDRjNDQgMjYgNDIgNjggMCA5MnoiIGZpbGw9IiNBRUQ1ODEiLz48cGF0aCBkPSJNNTAgOTRWMjAiIHN0cm9rZT0iI0YxRjhFOSIgc3Ryb2tlLXdpZHRoPSIyIiBmaWxsPSJub25lIi8+PC9nPjwvZz48L3N2Zz4=) no-repeat left bottom / contain; }
[data-testid="stSidebar"] { background:#F1F7E6; border-right:1px solid #DDE8CB; }
[data-testid="stSidebar"] .stAlert { background:#E4EDBF; border:1px solid #D3E0A0; border-radius:14px; color:#2E4A1F; }
.hero { display:flex; align-items:center; gap:22px; margin:6px 0 4px; }
.hero img { width:92px; height:92px; object-fit:contain; }
.hero h1 { font-size:2.5rem; font-weight:800; line-height:1.1; margin:0; color:#14281A; letter-spacing:-.02em; }
.hero-sub { color:#4F6650; font-size:1.02rem; margin:0 0 18px; }
.side-title { display:flex; align-items:center; gap:10px; font-size:1.6rem; font-weight:800; margin-bottom:6px; }
.side-title img { width:40px; height:40px; object-fit:contain; }
button[data-baseweb="tab"] { border-radius:12px 12px 0 0; padding:10px 18px; font-weight:600; color:#3D5A3D; }
button[data-baseweb="tab"][aria-selected="true"] { background:#E6F0D3; color:#1B5E20; }
[data-baseweb="tab-highlight"] { background:#1B5E20 !important; height:3px; }
[data-testid="stFileUploaderDropzone"] { background:rgba(255,255,255,.75); border:2px dashed #B9D3A0; border-radius:18px; padding:22px; }
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploaderDropzone"] button:hover,
[data-testid="stFileUploaderDropzone"] button:focus,
[data-testid="stFileUploaderDropzone"] button:focus:not(:active),
[data-testid="stFileUploaderDropzone"] button:active { background:#1B5E20 !important; color:#fff !important; border:none !important; border-radius:999px; padding:8px 26px; font-weight:700; }
[data-testid="stFileUploaderDropzone"] button:hover { background:#144a18 !important; }
[data-testid="stFileUploaderDropzone"] button * { color:#fff !important; fill:#fff !important; }
.stButton > button[kind="primary"],
.stButton > button[kind="primary"]:focus,
.stButton > button[kind="primary"]:focus:not(:active),
.stButton > button[kind="primary"]:active { background:#1B5E20 !important; border:none !important; border-radius:999px; padding:10px 28px; font-weight:700; color:#fff !important; }
.stButton > button[kind="primary"]:hover { background:#144a18 !important; color:#fff !important; }
.stButton > button[kind="primary"] * { color:#fff !important; }
[data-baseweb="select"] > div, .stNumberInput input { border-radius:12px; background:rgba(255,255,255,.85); }
[data-testid="stAlert"] { border-radius:14px; }
[data-testid="stProgress"] div[role="progressbar"] > div { background:#2E7D32; }
.block-container { position:relative; z-index:1; padding-top:2.2rem; }
@media (max-width:640px){ .hero h1{font-size:1.7rem;} .hero img{width:60px;height:60px;} }
</style>
""", unsafe_allow_html=True)

LOGO = "data:image/webp;base64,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"

import base64, os
_daun = os.path.join(os.path.dirname(os.path.abspath(__file__)), "daun_nilam.webp")
if os.path.exists(_daun):
    with open(_daun, "rb") as _f:
        _b64 = base64.b64encode(_f.read()).decode()
    st.markdown("""
<style>
.stApp::before { right:-30px; top:70px; width:330px; height:440px; opacity:.95;
  background:url(data:image/webp;base64,__DAUN__) no-repeat right top / contain; }
.stApp::after { right:-20px; bottom:-40px; left:auto; width:230px; height:300px; opacity:.9; transform:scaleX(-1) rotate(-12deg);
  background:url(data:image/webp;base64,__DAUN__) no-repeat right bottom / contain; }
@media (max-width:1100px){ .stApp::before{opacity:.25;} .stApp::after{opacity:.2;} }
</style>
""".replace("__DAUN__", _b64), unsafe_allow_html=True)

st.markdown("""
<style>
button[data-baseweb="tab"][aria-selected="true"], button[data-baseweb="tab"][aria-selected="true"] * { color:#1B5E20 !important; }
button[data-baseweb="tab"]:hover, button[data-baseweb="tab"]:hover * { color:#1B5E20 !important; }
[data-baseweb="tab-highlight"] { background-color:#1B5E20 !important; }
</style>
""", unsafe_allow_html=True)



@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()

st.markdown(f'<div class="hero"><img src="{LOGO}"><h1>Diagnosis Kesehatan Tanaman Nilam Aceh</h1></div>'
            '<p class="hero-sub">Klasifikasi citra dengan Convolutional Neural Network (CNN): sehat atau budok.</p>',
            unsafe_allow_html=True)

with st.sidebar:
    st.markdown(f'<div class="side-title"><img src="{LOGO}">Tentang</div>', unsafe_allow_html=True)
    st.write(
        "Aplikasi ini mengklasifikasikan kondisi tanaman nilam dari foto, "
        "lalu menampilkan penyebab, cara penanggulangan, dan langkah yang disarankan."
    )
    st.write("**Tips foto:** ambil dekat, cahaya cukup, fokus pada daun atau batang yang bergejala.")
    st.warning(
        "Hasil bersifat indikatif. Untuk keputusan penanganan (terutama penggunaan fungisida), "
        "konsultasikan dengan penyuluh pertanian atau BPTP setempat."
    )

tab_foto, tab_monitor = st.tabs(["📷 Diagnosis Foto", "📋 Checklist Monitoring"])

with tab_foto:
    file = st.file_uploader("Upload atau ambil foto tanaman/daun nilam", type=["jpg", "jpeg", "png", "webp"])

    if file:
        img = Image.open(file).convert("RGB")
        st.image(img, caption="Gambar yang dianalisis", use_container_width=True)

        arr = np.expand_dims(np.array(img.resize(IMG_SIZE), dtype="float32"), 0)
        probs = model.predict(arr, verbose=0)[0]
        idx = int(np.argmax(probs))
        label = CLASS_NAMES[idx]
        conf = float(probs[idx])
        info = INFO[label]
        st.session_state['hasil_foto'] = (label, conf)

        st.divider()

        if conf < THRESHOLD:
            st.warning(
                f"Model kurang yakin ({conf * 100:.1f}%). Coba foto ulang dengan pencahayaan lebih baik "
                "dan fokus pada daun/batang. Perkiraan sementara di bawah ini."
            )

        msg = f"**{info['judul']}** (tingkat keyakinan {conf * 100:.1f}%)"
        getattr(st, info["level"])(msg)

        st.write("**Probabilitas tiap kelas**")
        for name, p in zip(CLASS_NAMES, probs):
            st.progress(float(p), text=f"{name}: {p * 100:.1f}%")

        tab1, tab2, tab3 = st.tabs(["🔍 Diagnosis", "🛠️ Penanggulangan", "✅ Langkah yang disarankan"])

        with tab1:
            st.subheader("Penyebab")
            st.markdown(info["penyebab"])
            st.subheader("Ciri-ciri / gejala")
            for g in info["gejala"]:
                st.markdown(f"- {g}")

        with tab2:
            for p in info["penanggulangan"]:
                st.markdown(f"- {p}")

        with tab3:
            for waktu, isi in info["langkah"]:
                st.markdown(f"**{waktu}**")
                st.markdown(f"> {isi}")

        st.caption("Hasil bersifat indikatif dan tidak menggantikan pemeriksaan langsung oleh ahli.")

with tab_monitor:
    st.subheader("Checklist Monitoring Budidaya Nilam")
    st.caption("Isi kondisi lapangan, sistem menilai apakah sudah ideal atau perlu perbaikan.")

    c1, c2 = st.columns(2)
    with c1:
        fase = st.selectbox("Fase tanaman", ["Fase awal tanam", "Fase pertumbuhan / dewasa"])
        ph = st.number_input("pH tanah", min_value=3.0, max_value=9.0, value=6.0, step=0.1)
        lembap = st.selectbox("Kondisi kelembapan tanah",
                              ["Kering / pecah-pecah", "Lembap (tidak tergenang)", "Becek / tergenang"], index=1)
    with c2:
        naungan = st.slider("Naungan (%)", 0, 100, 40)
        gejala = st.multiselect(
            "Gejala yang terlihat",
            ["Daun menguning", "Bintik-bintik / bercak pada daun", "Daun layu",
             "Layu mendadak padahal air cukup", "Lubang pada daun", "Daun menggulung",
             "Akar bengkak / berbenjol"],
        )

    with st.expander("Pasca-panen (opsional)"):
        pa = st.number_input("Kadar Patchouli Alcohol / PA minyak (%)", min_value=0.0, max_value=100.0, value=0.0, step=0.5)

    if st.button("Evaluasi", type="primary"):
        hasil = []  # (parameter, nilai, status, catatan)

        # pH
        if 5.5 <= ph <= 6.5:
            hasil.append(("pH tanah", f"{ph:.1f}", "ok", "Dalam kisaran ideal (5,5 - 6,5)."))
        elif ph < 5.5:
            hasil.append(("pH tanah", f"{ph:.1f}", "warn", "Terlalu asam, penyerapan nutrisi terganggu. Pertimbangkan pengapuran sesuai anjuran."))
        else:
            hasil.append(("pH tanah", f"{ph:.1f}", "warn", "Di atas kisaran ideal. Cek ulang pengukuran dan kondisi lahan."))

        # kelembapan
        if lembap.startswith("Lembap"):
            hasil.append(("Kelembapan tanah", "Lembap", "ok", "Ideal: lembap tetapi tidak tergenang."))
        elif lembap.startswith("Kering"):
            hasil.append(("Kelembapan tanah", "Kering", "warn", "Tanah terlalu kering. Lakukan penyiraman atau mulsa untuk menjaga kelembapan."))
        else:
            hasil.append(("Kelembapan tanah", "Tergenang", "bad", "Risiko busuk akar dan penyakit layu. Perbaiki drainase segera."))

        # naungan
        if fase == "Fase awal tanam":
            if 30 <= naungan <= 50:
                hasil.append(("Naungan", f"{naungan}%", "ok", "Sesuai kisaran fase awal (30 - 50%)."))
            elif naungan < 30:
                hasil.append(("Naungan", f"{naungan}%", "warn", "Kurang, daun muda berisiko terbakar sinar matahari langsung. Tambah naungan."))
            else:
                hasil.append(("Naungan", f"{naungan}%", "warn", "Terlalu rapat, pertumbuhan bisa terhambat dan lahan jadi lembap. Kurangi naungan."))
        else:
            hasil.append(("Naungan", f"{naungan}%", "info", "Acuan 30 - 50% berlaku untuk fase awal tanam, tidak dinilai untuk fase ini."))

        # gejala
        saran = {
            "Daun menguning": "Bisa karena kekurangan nitrogen atau infeksi virus (PogoPV). Cek pemupukan; bila disertai pola mosaik/keriting, curigai virus dan cabut tanaman.",
            "Bintik-bintik / bercak pada daun": "Periksa indikasi budok atau bercak daun. Cocokkan dengan diagnosis foto.",
            "Daun layu": "Cek akar dan batang serta kelembapan tanah, bedakan layu karena kurang air dengan layu penyakit.",
            "Layu mendadak padahal air cukup": "Indikasi kuat layu bakteri. Cabut dan musnahkan tanaman, sterilkan alat.",
            "Lubang pada daun": "Indikasi hama pemakan daun. Periksa keberadaan ulat pada permukaan bawah daun.",
            "Daun menggulung": "Indikasi ulat penggulung daun. Buang gulungan daun dan pantau populasi hama.",
            "Akar bengkak / berbenjol": "Indikasi nematoda bintil akar (Meloidogyne). Perbaiki pengolahan tanah dan tambahkan bahan organik.",
        }
        if gejala:
            for g in gejala:
                lvl = "bad" if g.startswith("Layu mendadak") else "warn"
                hasil.append(("Gejala", g, lvl, saran[g]))
        else:
            hasil.append(("Gejala", "Tidak ada", "ok", "Tidak ada gejala yang dilaporkan."))

        # pasca panen
        if pa > 0:
            if pa >= 30:
                hasil.append(("Kadar PA minyak", f"{pa:.1f}%", "ok", "Memenuhi acuan minimum (sekitar 30% atau lebih)."))
            else:
                hasil.append(("Kadar PA minyak", f"{pa:.1f}%", "warn", "Di bawah acuan minimum (sekitar 30%). Cek proses panen, pengeringan, dan penyulingan."))

        # tampilkan
        ikon = {"ok": "🟢", "warn": "🟡", "bad": "🔴", "info": "ℹ️"}
        for p, v, s, cat in hasil:
            st.markdown(f"{ikon[s]} **{p}: {v}**  \n{cat}")

        n_bad = sum(1 for h in hasil if h[2] == "bad")
        n_warn = sum(1 for h in hasil if h[2] == "warn")
        st.divider()
        if n_bad:
            st.error(f"Status keseluruhan: PERLU TINDAKAN SEGERA ({n_bad} kritis, {n_warn} perlu perbaikan).")
        elif n_warn:
            st.warning(f"Status keseluruhan: PERLU PERBAIKAN ({n_warn} parameter).")
        else:
            st.success("Status keseluruhan: kondisi budidaya baik.")

        # gabung dengan diagnosis foto
        if "hasil_foto" in st.session_state:
            lbl, cf = st.session_state["hasil_foto"]
            st.info(f"Diagnosis foto terakhir: **{lbl}** ({cf * 100:.1f}%). "
                    "Pertimbangkan bersama hasil checklist di atas.")

    st.caption("Rentang acuan: pH 5,5 - 6,5, naungan 30 - 50% (fase awal), kadar PA minimal sekitar 30%. Sesuaikan dengan anjuran penyuluh/BPTP setempat.")