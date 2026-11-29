import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import urllib.request
import json
from datetime import datetime, timezone
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)

st.set_page_config(
    page_title="Dashboard Evaluasi Keamanan Data Mahasiswa (LMS CeLOE)",
    layout="wide",
)

st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .block-container { padding-top: 1.2rem !important; padding-bottom: 1.2rem !important; }
    [data-testid="stMetricLabel"] p { font-size: 0.96rem !important; font-weight: 600 !important; color: #334155 !important; }
    [data-testid="stMetricValue"] div { font-size: 1.62rem !important; font-weight: 700 !important; }
    hr { margin-top: 0.7rem !important; margin-bottom: 0.7rem !important; }
    .pipeline-box {
        border-radius: 8px;
        padding: 12px 10px;
        text-align: center;
        min-height: 78px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    </style>
""", unsafe_allow_html=True)

# =====================================================================
# 1. BANGKITKAN DATA DUMMY & LATIH ISOLATION FOREST (IDENTIK SIMULASI PAPER)
# =====================================================================
@st.cache_resource
def bangun_model_dan_dataset_paper():
    rng = np.random.default_rng(42)

    JUMLAH_HARI = 14
    roles = {'mahasiswa': 1200, 'dosen': 60, 'staf': 15, 'admin': 5}
    rata_request = {'mahasiswa': 60, 'dosen': 90, 'staf': 40, 'admin': 70}
    rata_volume  = {'mahasiswa': 25, 'dosen': 80, 'staf': 20, 'admin': 40}

    rows, uid = [], 0
    for role, n in roles.items():
        for _ in range(n):
            uid += 1
            hari_aktif = rng.choice(JUMLAH_HARI, size=rng.integers(5, 12), replace=False)
            for d in hari_aktif:
                jam    = int(np.clip(rng.normal(13 if role != 'mahasiswa' else 15, 3), 6, 23))
                login  = rng.poisson(2) + 1
                gagal  = rng.poisson(0.2)
                device = int(rng.random() < 0.05)
                req    = int(rng.normal(rata_request[role], 15))
                tolak  = rng.poisson(0.3)
                aksi   = rng.integers(1, 5) if role == 'mahasiswa' else rng.integers(2, 7)
                vol    = int(abs(rng.normal(rata_volume[role], 8)))
                rows.append([uid, role, d, jam, login, gagal, device,
                             max(req, 5), tolak, aksi, vol, 0, 'normal'])

    kolom = ['user', 'role', 'day', 'hour', 'login', 'fail', 'dev',
             'req', 'denied', 'act', 'vol', 'label', 'skenario']
    df_sim = pd.DataFrame(rows, columns=kolom)

    def sisipkan(jumlah, kode, ubah):
        nonlocal df_sim
        for _ in range(jumlah):
            r = df_sim.sample(1, random_state=int(rng.integers(1e9))).iloc[0].copy()
            ubah(r)
            r['label'], r['skenario'] = 1, kode
            df_sim = pd.concat([df_sim, r.to_frame().T])

    # S1: mahasiswa mencoba membuka data mahasiswa lain
    sisipkan(25, 'S1', lambda r: (r.__setitem__('denied', rng.integers(8, 20)),
                                  r.__setitem__('req', rng.integers(120, 200))))
    # S2: akun dosen dicuri
    sisipkan(25, 'S2', lambda r: (r.__setitem__('dev', 1),
                                  r.__setitem__('hour', rng.integers(0, 5)),
                                  r.__setitem__('fail', rng.integers(3, 8)),
                                  r.__setitem__('vol', rng.integers(100, 200))))
    # S4: login tidak biasa (brute force dini hari)
    sisipkan(20, 'S4', lambda r: (r.__setitem__('fail', rng.integers(6, 15)),
                                  r.__setitem__('hour', rng.integers(0, 5)),
                                  r.__setitem__('login', rng.integers(6, 12))))
    # S5: unduh data massal
    sisipkan(20, 'S5', lambda r: (r.__setitem__('req', rng.integers(300, 600)),
                                  r.__setitem__('vol', rng.integers(250, 500))))

    df_sim = df_sim.reset_index(drop=True)

    fitur = ['login', 'fail', 'hour', 'dev', 'req', 'denied', 'act', 'vol']
    X = df_sim[fitur].astype(float).values
    y = df_sim['label'].astype(int).values

    model = IsolationForest(
        n_estimators=100,
        max_samples=256,
        contamination=0.01,
        random_state=42,
    ).fit(X)

    skor = -model.score_samples(X)
    pred = (model.predict(X) == -1).astype(int)
    ambang = float(skor[pred == 1].min())

    df_sim["skor_anomali"] = skor
    df_sim["prediksi"] = pred

    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    metrik = {
        "total": len(df_sim),
        "anomali": int(y.sum()),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": round(precision_score(y, pred) * 100, 1),
        "recall": round(recall_score(y, pred) * 100, 1),
        "f1": round(f1_score(y, pred) * 100, 1),
        "fpr": round(fp / (fp + tn) * 100, 2),
        "auc": round(roc_auc_score(y, skor), 3),
        "ambang": round(ambang, 3),
        "ambang_raw": ambang,
        "mean_norm": round(float(skor[y == 0].mean()), 2),
        "mean_anom": round(float(skor[y == 1].mean()), 2),
    }

    # Saran 2: Label sumbu X ringkas & jelas agar tidak terpotong
    label_skenario_map = {
        "S1": "S1: Akses Data Lain",
        "S2": "S2: Akun Dosen Dicuri",
        "S4": "S4: Brute Force Dini Hari",
        "S5": "S5: Unduh Data Massal",
    }

    per_skenario = (
        df_sim[df_sim["label"] == 1]
        .groupby("skenario")["prediksi"]
        .agg(["count", "sum"])
        .reset_index()
    )
    per_skenario.columns = ["Kode", "Jumlah", "Terdeteksi"]
    per_skenario["Skenario"] = per_skenario["Kode"].map(label_skenario_map)
    per_skenario["Recall (%)"] = (
        per_skenario["Terdeteksi"] / per_skenario["Jumlah"] * 100
    ).round(1)

    return model, df_sim, metrik, per_skenario


if_model, df_paper, metrik_paper, df_recall_skenario = bangun_model_dan_dataset_paper()

# =====================================================================
# 2. INISIALISASI STATE & PRESET SKENARIO
# =====================================================================
if "riwayat_uji" not in st.session_state:
    st.session_state.riwayat_uji = []
if "toast_msg" not in st.session_state:
    st.session_state.toast_msg = None

defaults = {
    "p_nama": "Normal: Mahasiswa Buka Kelas Sendiri",
    "p_peran": "Mahasiswa",
    "p_tujuan": "Portal LMS CeLOE",
    "p_mfa": True,
    "p_owner": True,
    "p_login": 2,
    "p_fail": 0,
    "p_hour": 14,
    "p_dev": "Perangkat Terdaftar (0)",
    "p_req": 55,
    "p_denied": 0,
    "p_act": 3,
    "p_vol": 22,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

if st.session_state.toast_msg:
    st.toast(st.session_state.toast_msg[0], icon=st.session_state.toast_msg[1])
    st.session_state.toast_msg = None

# =====================================================================
# 3. HEADER PORTAL RESMI
# =====================================================================
def cek_gateway_lokal():
    try:
        with urllib.request.urlopen("http://localhost:8080/health", timeout=0.4) as r:
            return r.status == 200
    except Exception:
        return False


gateway_lokal_aktif = cek_gateway_lokal()
status_badge = "● Server Gateway Lokal Aktif (:8080)" if gateway_lokal_aktif else "● Prototipe Gateway CeLOE • Online"

h1, h2 = st.columns([4.2, 1.8])
with h1:
    st.markdown("""
        <div style="font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.8px; color: #3b82f6; font-weight: 700; margin-bottom: -12px;">
            Zero Trust Architecture • Microsegmentation • Anomaly Detection
        </div>
    """, unsafe_allow_html=True)
    st.markdown("## Dashboard Evaluasi Keamanan Data Mahasiswa (LMS CeLOE)")

with h2:
    st.markdown(f"""
        <div style="margin-top: 22px; background: rgba(22, 163, 74, 0.14); border: 1px solid #16a34a; color: #22c55e; padding: 7px 14px; border-radius: 20px; text-align: center; font-weight: 700; font-size: 0.84rem;">
            {status_badge}
        </div>
    """, unsafe_allow_html=True)

# =====================================================================
# 4. BAGIAN 1: PANEL PENGUJIAN KONTROL AKSES & DETEKSI ANOMALI
# =====================================================================
with st.expander("Panel Pengujian Kontrol Akses & Deteksi Anomali LMS CeLOE", expanded=True):
    st.caption("**Pilih Skenario Pengujian Cepat:**")
    b_row1 = st.columns(3)
    b_row2 = st.columns(3)

    if b_row1[0].button("Normal: Mahasiswa Buka Kelas Sendiri", use_container_width=True):
        st.session_state.update({
            "p_nama": "Normal: Mahasiswa Buka Kelas Sendiri",
            "p_peran": "Mahasiswa", "p_tujuan": "Portal LMS CeLOE",
            "p_mfa": True, "p_owner": True,
            "p_login": 2, "p_fail": 0, "p_hour": 14, "p_dev": "Perangkat Terdaftar (0)",
            "p_req": 55, "p_denied": 0, "p_act": 3, "p_vol": 22
        })
        st.rerun()

    if b_row1[1].button("Buka Data Mahasiswa Lain", use_container_width=True):
        st.session_state.update({
            "p_nama": "Buka Data Mahasiswa Lain",
            "p_peran": "Mahasiswa", "p_tujuan": "Portal LMS CeLOE",
            "p_mfa": True, "p_owner": False,
            "p_login": 2, "p_fail": 0, "p_hour": 15, "p_dev": "Perangkat Terdaftar (0)",
            "p_req": 150, "p_denied": 12, "p_act": 3, "p_vol": 28
        })
        st.rerun()

    if b_row1[2].button("Akun Dosen Dipakai Pihak Lain", use_container_width=True):
        st.session_state.update({
            "p_nama": "Akun Dosen Dipakai Pihak Lain",
            "p_peran": "Dosen", "p_tujuan": "Portal LMS CeLOE",
            "p_mfa": True, "p_owner": True,
            "p_login": 3, "p_fail": 5, "p_hour": 2, "p_dev": "Perangkat Baru (1)",
            "p_req": 95, "p_denied": 1, "p_act": 5, "p_vol": 155
        })
        st.rerun()

    if b_row2[0].button("Akses Langsung Database Moodle", use_container_width=True):
        st.session_state.update({
            "p_nama": "Akses Langsung Database Moodle",
            "p_peran": "Mahasiswa", "p_tujuan": "Database Moodle",
            "p_mfa": True, "p_owner": True,
            "p_login": 2, "p_fail": 0, "p_hour": 11, "p_dev": "Perangkat Terdaftar (0)",
            "p_req": 45, "p_denied": 3, "p_act": 2, "p_vol": 15
        })
        st.rerun()

    if b_row2[1].button("Login Gagal Berulang (Dini Hari)", use_container_width=True):
        st.session_state.update({
            "p_nama": "Login Gagal Berulang (Dini Hari)",
            "p_peran": "Mahasiswa", "p_tujuan": "Portal LMS CeLOE",
            "p_mfa": False, "p_owner": True,
            "p_login": 9, "p_fail": 11, "p_hour": 2, "p_dev": "Perangkat Baru (1)",
            "p_req": 70, "p_denied": 2, "p_act": 2, "p_vol": 18
        })
        st.rerun()

    if b_row2[2].button("Unduh Banyak Data Sekaligus", use_container_width=True):
        st.session_state.update({
            "p_nama": "Unduh Banyak Data Sekaligus",
            "p_peran": "Dosen", "p_tujuan": "Penyimpanan Berkas",
            "p_mfa": True, "p_owner": True,
            "p_login": 2, "p_fail": 0, "p_hour": 16, "p_dev": "Perangkat Terdaftar (0)",
            "p_req": 420, "p_denied": 0, "p_act": 4, "p_vol": 360
        })
        st.rerun()

    st.markdown("<div style='margin-top:8px;'></div>", unsafe_allow_html=True)

    peran_opts = ["Mahasiswa", "Dosen", "Staf LAK", "Admin CeLOE", "Pihak Eksternal"]
    tujuan_opts = ["Portal LMS CeLOE", "Dashboard Staf LAK", "Database Moodle", "Penyimpanan Berkas"]
    dev_opts = ["Perangkat Terdaftar (0)", "Perangkat Baru (1)"]

    u1, u2, u3, u4 = st.columns([1.8, 2.0, 1.5, 1.8])
    in_peran = u1.selectbox("Peran Pengguna SSO", peran_opts, index=peran_opts.index(st.session_state.p_peran))
    in_tujuan = u2.selectbox("Layanan Tujuan", tujuan_opts, index=tujuan_opts.index(st.session_state.p_tujuan))
    u3.markdown("<div style='margin-top:26px;'></div>", unsafe_allow_html=True)
    in_mfa = u3.checkbox("Verifikasi MFA Aktif", value=st.session_state.p_mfa)
    u4.markdown("<div style='margin-top:26px;'></div>", unsafe_allow_html=True)
    in_owner = u4.checkbox("Pemilik Data / Anggota Kelas Sah", value=st.session_state.p_owner)

    f1, f2, f3, f4 = st.columns(4)
    in_login = f1.number_input("Frekuensi Login (per hari)", min_value=1, max_value=50, value=int(st.session_state.p_login))
    in_fail = f2.number_input("Jumlah Login Gagal", min_value=0, max_value=50, value=int(st.session_state.p_fail))
    in_hour = f3.slider("Jam Akses (0 - 23)", min_value=0, max_value=23, value=int(st.session_state.p_hour))
    in_dev = f4.selectbox("Status Perangkat", dev_opts, index=dev_opts.index(st.session_state.p_dev))

    f5, f6, f7, f8 = st.columns(4)
    in_req = f5.number_input("Frekuensi Permintaan (Request)", min_value=1, max_value=1000, value=int(st.session_state.p_req))
    in_denied = f6.number_input("Jumlah Akses Ditolak (HTTP 403)", min_value=0, max_value=100, value=int(st.session_state.p_denied))
    in_act = f7.number_input("Variasi Jenis Tindakan", min_value=1, max_value=20, value=int(st.session_state.p_act))
    in_vol = f8.number_input("Volume Objek Diakses (File/Nilai)", min_value=1, max_value=1000, value=int(st.session_state.p_vol))

    a1, a2 = st.columns([3, 1.5])
    if a1.button("Jalankan Evaluasi Akses", type="primary", use_container_width=True):
        # Lapis 1: Evaluasi Zero Trust Access Control (MFA + Kepemilikan Data)
        zt_lolos = True
        zt_pesan = "LOLOS (Identitas & Hak Sah)"
        if not in_mfa:
            zt_lolos = False
            zt_pesan = "DITOLAK (MFA Belum Aktif)"
        elif not in_owner:
            zt_lolos = False
            zt_pesan = "DITOLAK (Bukan Pemilik Data)"

        # Lapis 2: Evaluasi Matriks Komunikasi Microsegmentation (Tabel II Paper)
        aturan_segmen = {
            ("Mahasiswa", "Portal LMS CeLOE"): True,
            ("Dosen", "Portal LMS CeLOE"): True,
            ("Dosen", "Penyimpanan Berkas"): True,
            ("Staf LAK", "Dashboard Staf LAK"): True,
            ("Staf LAK", "Portal LMS CeLOE"): True,
            ("Admin CeLOE", "Portal LMS CeLOE"): True,
            ("Admin CeLOE", "Dashboard Staf LAK"): True,
            ("Admin CeLOE", "Database Moodle"): True,
            ("Admin CeLOE", "Penyimpanan Berkas"): True,
            ("Pihak Eksternal", "Portal LMS CeLOE"): True,
        }
        segmen_lolos = aturan_segmen.get((in_peran, in_tujuan), False)

        # Lapis 3: Hitung Skor Isolation Forest (8 Fitur Moodle)
        dev_num = 1 if "(1)" in in_dev else 0
        fitur_uji = np.array([[
            float(in_login), float(in_fail), float(in_hour), float(dev_num),
            float(in_req), float(in_denied), float(in_act), float(in_vol)
        ]])
        skor_raw = float(-if_model.score_samples(fitur_uji)[0])
        skor_if = round(skor_raw, 3)
        ambang_s = metrik_paper["ambang"]
        is_anomali = skor_raw >= metrik_paper["ambang_raw"]

        # Keputusan Terintegrasi Sesuai Gambar 1 & Gambar 2 Paper
        if not zt_lolos:
            seg_pesan = "Tidak Sampai Tahap Ini"
            if_pesan = f"{'ANOMALI' if is_anomali else 'NORMAL'} (Skor s = {skor_if:.3f})"
            keputusan = "DITOLAK (Akses Diblokir)"
            ket = f"Diblokir Zero Trust: {zt_pesan}"
            st.session_state.toast_msg = (f"DITOLAK: {zt_pesan}", "🛡️")
        elif not segmen_lolos:
            seg_pesan = "DITOLAK (Akses Lintas Segmen)"
            if_pesan = f"{'ANOMALI' if is_anomali else 'NORMAL'} (Skor s = {skor_if:.3f})"
            keputusan = "DITOLAK (Akses Diblokir)"
            ket = f"Diblokir Microsegmentation: {in_peran} tidak diizinkan menuju {in_tujuan}"
            st.session_state.toast_msg = (f"DITOLAK: Jalur {in_peran} ke {in_tujuan} dilarang!", "🚫")
        else:
            seg_pesan = "LOLOS (Jalur Layanan Sesuai)"
            if is_anomali:
                if_pesan = f"ANOMALI (Skor s = {skor_if:.3f} >= {ambang_s})"
                keputusan = "PERINGATAN ADMIN (Perlu Verifikasi MFA Tambahan)"
                ket = f"Skor Isolation Forest ({skor_if:.3f}) melewati ambang {ambang_s}"
                st.session_state.toast_msg = (f"PERINGATAN ADMIN: Terdeteksi anomali (s = {skor_if:.3f})!", "🚨")
            else:
                if_pesan = f"NORMAL (Skor s = {skor_if:.3f} < {ambang_s})"
                keputusan = "DIIZINKAN (Akses Diberikan)"
                ket = "Seluruh pemeriksaan keamanan dan perilaku normal terpenuhi"
                st.session_state.toast_msg = (f"DIIZINKAN: Akses normal (s = {skor_if:.3f})", "✅")

        st.session_state.riwayat_uji.append({
            "Waktu": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
            "Skenario Uji": st.session_state.p_nama,
            "Peran Pengguna": in_peran,
            "Layanan Tujuan": in_tujuan,
            "Skor Isolation Forest": skor_if,
            "Status Deteksi": "Anomali" if is_anomali else "Normal",
            "Keputusan Sistem": keputusan,
            "Keterangan Analisis": ket,
            "zt_status": zt_pesan,
            "seg_status": seg_pesan,
            "if_status": if_pesan,
        })
        st.rerun()

    if a2.button("Hapus Riwayat Uji", use_container_width=True):
        st.session_state.riwayat_uji = []
        st.session_state.toast_msg = ("Riwayat pengujian berhasil dibersihkan.", "🗑️")
        st.rerun()

# =====================================================================
# 5. BAGIAN 2: ALUR PEMERIKSAAN 3 LAPIS (4 KOTAK STATUS)
# =====================================================================
def render_card(judul, isi, bg, border, color):
    return f"""
    <div class="pipeline-box" style="background:{bg}; border:1.5px solid {border};">
        <div style="font-size:0.80rem; font-weight:700; color:#475569; margin-bottom:4px;">{judul}</div>
        <div style="font-size:0.92rem; font-weight:700; color:{color};">{isi}</div>
    </div>
    """

HIJAU = ("#dcfce7", "#16a34a", "#15803d")
MERAH = ("#fee2e2", "#dc2626", "#b91c1c")
KUNING = ("#fef3c7", "#d97706", "#b45309")
ABU = ("#f1f5f9", "#cbd5e1", "#64748b")

if len(st.session_state.riwayat_uji) > 0:
    last = st.session_state.riwayat_uji[-1]
    c_zt = HIJAU if "LOLOS" in last["zt_status"] else MERAH
    c_seg = HIJAU if "LOLOS" in last["seg_status"] else (ABU if "Tidak" in last["seg_status"] else MERAH)
    c_if = KUNING if "ANOMALI" in last["if_status"] else HIJAU
    c_kep = HIJAU if "DIIZINKAN" in last["Keputusan Sistem"] else (KUNING if "PERINGATAN" in last["Keputusan Sistem"] else MERAH)

    st.markdown("**Alur Pemeriksaan Permintaan Terakhir**")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(render_card("1. Zero Trust & Hak Milik Data", last["zt_status"], *c_zt), unsafe_allow_html=True)
    k2.markdown(render_card("2. Isolasi Segmen (Docker Gateway)", last["seg_status"], *c_seg), unsafe_allow_html=True)
    k3.markdown(render_card("3. Deteksi Anomali (Isolation Forest)", last["if_status"], *c_if), unsafe_allow_html=True)
    k4.markdown(render_card("4. Keputusan & Respons Sistem", last["Keputusan Sistem"], *c_kep), unsafe_allow_html=True)
else:
    st.info("Pilih salah satu skenario pengujian di atas, lalu klik **Jalankan Evaluasi Akses** untuk melihat alur pemeriksaan 3 lapis.")

st.divider()

# =====================================================================
# 6. BAGIAN 3: HASIL EVALUASI DATASET MAKALAH (10.287 OBSERVASI)
# =====================================================================
st.markdown("### Hasil Evaluasi Model Isolation Forest pada Dataset Log CeLOE (10.287 Observasi)")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total Observasi Log", f"{metrik_paper['total']:,} Data".replace(",", "."))
m2.metric("Skor Pemisahan (AUC)", f"{metrik_paper['auc']:.3f}".replace(".", ","))
m3.metric("Tingkat Deteksi (Recall)", f"{metrik_paper['recall']}%".replace(".", ","))
m4.metric("Ketepatan Deteksi (Precision)", f"{metrik_paper['precision']}%".replace(".", ","))
m5.metric("Ambang Batas Skor (s)", f"{metrik_paper['ambang']:.3f}".replace(".", ","))

g1, g2 = st.columns(2)

with g1:
    st.markdown("**Grafik 1: Persentase Deteksi (Recall) per Skenario Ancaman**")
    chart_recall = (
        alt.Chart(df_recall_skenario)
        .encode(
            x=alt.X("Skenario:N", axis=alt.Axis(labelAngle=0, labelLimit=200, title=None)),
            y=alt.Y("Recall (%):Q", scale=alt.Scale(domain=[0, 115]), title="Recall (%)"),
            tooltip=["Skenario", "Jumlah", "Terdeteksi", "Recall (%)"],
        )
    )
    bars = chart_recall.mark_bar(size=48, color="#2563eb", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
    labels = chart_recall.mark_text(dy=-8, fontWeight="bold", fontSize=12, color="#e2e8f0").encode(text="Recall (%):Q")
    st.altair_chart((bars + labels).properties(height=245), use_container_width=True)

with g2:
    st.markdown("**Grafik 2: Sebaran Skor Normal vs Anomali (dan Posisi Uji Terakhir)**")
    df_hist = df_paper[["skor_anomali", "label"]].copy()
    df_hist["Kategori"] = df_hist["label"].map({0: "Normal (10.197)", 1: "Anomali Sisipan (90)"})
    chart_dist = (
        alt.Chart(df_hist)
        .mark_bar(opacity=0.85)
        .encode(
            x=alt.X("skor_anomali:Q", bin=alt.Bin(maxbins=35), title="Skor Anomali s(x,n)"),
            y=alt.Y("count():Q", scale=alt.Scale(type="symlog"), title="Jumlah Observasi (Skala Log)"),
            color=alt.Color(
                "Kategori:N",
                scale=alt.Scale(
                    domain=["Normal (10.197)", "Anomali Sisipan (90)"],
                    range=["#60a5fa", "#ef4444"]
                ),
            ),
            tooltip=["Kategori", alt.Tooltip("count():Q", title="Jumlah Observasi")],
        )
    )

    df_thresh = pd.DataFrame({"x": [metrik_paper["ambang"]]})
    rule_thresh = alt.Chart(df_thresh).mark_rule(color="#94a3b8", strokeDash=[4, 4], size=1.5).encode(x="x:Q")

    layers = [chart_dist, rule_thresh]

    if len(st.session_state.riwayat_uji) > 0:
        skor_uji_terakhir = st.session_state.riwayat_uji[-1]["Skor Isolation Forest"]
        df_uji_line = pd.DataFrame({"x": [skor_uji_terakhir]})
        rule_uji = alt.Chart(df_uji_line).mark_rule(
            color="#22c55e" if skor_uji_terakhir < metrik_paper["ambang"] else "#f59e0b", size=2.5
        ).encode(x="x:Q")
        text_uji = alt.Chart(df_uji_line).mark_text(
            align="left", dx=5, dy=-95, fontWeight="bold", fontSize=11,
            color="#22c55e" if skor_uji_terakhir < metrik_paper["ambang"] else "#f59e0b"
        ).encode(x="x:Q", text=alt.value(f"Uji Terakhir: {skor_uji_terakhir:.3f}"))
        layers.extend([rule_uji, text_uji])

    st.altair_chart(alt.layer(*layers).properties(height=245), use_container_width=True)

t1, t2 = st.columns(2)
with t1:
    st.markdown("**Tabel Ringkasan Matriks Klasifikasi (Confusion Matrix)**")
    df_cm = pd.DataFrame({
        "Kondisi Aktual": ["Aktual Anomali (90)", "Aktual Normal (10.197)"],
        "Prediksi Anomali": [f"TP = {metrik_paper['tp']}", f"FP = {metrik_paper['fp']}"],
        "Prediksi Normal": [f"FN = {metrik_paper['fn']}", f"TN = {metrik_paper['tn']:,}".replace(",", ".")],
    })
    st.dataframe(df_cm, use_container_width=True, hide_index=True)

with t2:
    st.markdown("**Tabel Aturan Komunikasi Antarsegmen LMS CeLOE**")
    df_matriks = pd.DataFrame({
        "Peran Sumber": ["Mahasiswa", "Dosen", "Staf LAK", "Admin CeLOE", "Pihak Eksternal"],
        "Layanan Diizinkan": [
            "Portal LMS CeLOE (Kelas Diikuti)",
            "Portal LMS CeLOE & Penyimpanan Berkas",
            "Dashboard Staf LAK & Portal LMS",
            "Seluruh Layanan (VPN + MFA)",
            "Portal LMS CeLOE (Terbatas)",
        ],
        "Akses Ditolak (Default)": [
            "Database Moodle & Dashboard LAK",
            "Database Moodle",
            "Database Moodle",
            "-",
            "Database Moodle & Penyimpanan Berkas",
        ],
    })
    st.dataframe(df_matriks, use_container_width=True, hide_index=True)

st.divider()

# =====================================================================
# 7. BAGIAN 4: LOG AUDIT PENGUJIAN KONTROL AKSES
# =====================================================================
st.markdown("### Log Audit Pengujian Kontrol Akses")

if len(st.session_state.riwayat_uji) > 0:
    df_log = pd.DataFrame(st.session_state.riwayat_uji)
    kolom_tampil = [
        "Waktu", "Skenario Uji", "Peran Pengguna", "Layanan Tujuan",
        "Skor Isolation Forest", "Status Deteksi", "Keputusan Sistem", "Keterangan Analisis"
    ]
    df_tampil = df_log[kolom_tampil]

    dl1, dl2, _ = st.columns([1.5, 1.5, 4])
    dl1.download_button(
        "Unduh Laporan CSV",
        data=df_tampil.to_csv(index=False).encode("utf-8"),
        file_name="log_audit_celoe_zta.csv",
        mime="text/csv",
        use_container_width=True,
    )
    dl2.download_button(
        "Unduh Data JSON",
        data=json.dumps(st.session_state.riwayat_uji, indent=2).encode("utf-8"),
        file_name="log_audit_celoe_zta.json",
        mime="application/json",
        use_container_width=True,
    )

    st.dataframe(df_tampil, use_container_width=True, hide_index=True)
else:
    st.caption("Belum ada rekaman audit pengujian pada sesi ini.")

# =====================================================================
# 8. FOOTER PORTAL RESMI
# =====================================================================
st.markdown("""
    <div style="margin-top: 28px; padding-top: 16px; border-top: 1px solid #cbd5e1; text-align: center; color: #64748b; font-size: 0.81rem; line-height: 1.55;">
        <strong style="color: #475569;">Perancangan dan Evaluasi Sistem Keamanan Data Mahasiswa Berbasis Zero Trust Architecture dengan Microsegmentation Network</strong><br>
        Integrasi Kontrol Akses Zero Trust, Isolasi Segmen Layanan, dan Deteksi Anomali Isolation Forest — Studi Kasus LMS CeLOE<br>
        Program Studi S1 Teknik Komputer • Fakultas Teknik Elektro • Telkom University Surabaya (2026)
    </div>
""", unsafe_allow_html=True)