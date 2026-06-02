import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Sistem Prediksi Fuzzy Sugeno", layout="wide")

st.title("Sistem Prediksi Pendaftar Mahasiswa")
st.write("Tambahkan atau ubah data historis pada tabel di bawah ini untuk menghitung prediksi secara dinamis.")

# --- FUNGSI-FUNGSI LOGIKA FUZZY ---

def fungsi_keanggotaan_penerimaan(x):
    """Fuzzifikasi untuk variabel Input 1: Mahasiswa Diterima (x) Domain: [66, 151]"""
    if x <= 66: u_berkurang = 1.0
    elif 66 < x <= 151: u_berkurang = (151 - x) / 85.0
    else: u_berkurang = 0.0

    if x <= 66: u_bertambah = 0.0
    elif 66 < x <= 151: u_bertambah = (x - 66) / 85.0
    else: u_bertambah = 1.0

    return u_berkurang, u_bertambah

def fungsi_keanggotaan_registrasi(y):
    """Fuzzifikasi untuk variabel Input 2: Mahasiswa Registrasi (y) Domain: [64, 163]"""
    if y <= 64: u_sedikit = 1.0
    elif 64 < y <= 163: u_sedikit = (163 - y) / 99.0
    else: u_sedikit = 0.0

    if y <= 64: u_banyak = 0.0
    elif 64 < y <= 163: u_banyak = (y - 64) / 99.0
    else: u_banyak = 1.0

    return u_sedikit, u_banyak

def prediksi_sugeno(mhs_diterima, registrasi):
    """Fungsi utama untuk Inferensi dan Defuzzifikasi Logika Fuzzy Sugeno"""
    u_berkurang, u_bertambah = fungsi_keanggotaan_penerimaan(mhs_diterima)
    u_sedikit, u_banyak = fungsi_keanggotaan_registrasi(registrasi)

    # Inferensi (Alpha Predikat)
    a1 = min(u_berkurang, u_banyak)   # [R1]
    a2 = min(u_berkurang, u_sedikit)  # [R2]
    a3 = min(u_bertambah, u_banyak)   # [R3]
    a4 = min(u_bertambah, u_sedikit)  # [R4]

    # Menentukan Nilai Z (Sugeno Orde Satu)
    z1 = registrasi - mhs_diterima
    z2 = mhs_diterima
    z3 = mhs_diterima
    z4 = (1.25 * registrasi) - mhs_diterima

    # Defuzzifikasi (Metode Weight Average)
    pembilang = (a1 * z1) + (a2 * z2) + (a3 * z3) + (a4 * z4)
    penyebut = a1 + a2 + a3 + a4

    if penyebut == 0: return 0

    nilai_z_akhir = pembilang / penyebut
    return round(nilai_z_akhir) 

# --- MANAGEMENT DATA AWAL (SESSION STATE) ---
# Menginisialisasi data awal agar pengguna tidak mulai dari tabel kosong
if 'data_awal' not in st.session_state:
    st.session_state.data_awal = pd.DataFrame({
        'Tahun Ajaran': ['2014/2015', '2015/2016', '2016/2017', '2017/2018', '2018/2019'],
        'Mahasiswa Diterima': [109, 151, 98, 90, 66], 
        'Mahasiswa Registrasi': [127, 163, 100, 90, 64],
        'Pendaftar Rill (A)': [150, 186, 127, 106, 80] 
    })

# --- UI TABEL INPUT INTERAKTIF ---
st.subheader(" Modifikasi & Tambah Data")
st.info("Klik baris kosong paling bawah untuk menambah data baru. Double-klik pada sel untuk mengubah nilai.")

# Komponen Tabel Editor Dinamis
df_input = st.data_editor(
    st.session_state.data_awal, 
    num_rows="dynamic", 
    use_container_width=True,
    key="editor_data"
)

# Tombol untuk memproses data yang diinputkan
if st.button("Proses Prediksi & Tampilkan Grafik", type="primary"):
    
    if df_input.empty:
        st.warning("Data tidak boleh kosong! Silakan masukkan minimal 1 baris data.")
    else:
        # Salin data dari editor untuk pemrosesan matematika
        df_hasil = df_input.copy()
        
        # Menerapkan fungsi prediksi fuzzy sugeno ke data baru
        df_hasil['Hasil Prediksi (F)'] = df_hasil.apply(
            lambda row: prediksi_sugeno(row['Mahasiswa Diterima'], row['Mahasiswa Registrasi']), axis=1
        )

        # Menghitung Error dan AFER
        df_hasil['|A - F|'] = abs(df_hasil['Pendaftar Rill (A)'] - df_hasil['Hasil Prediksi (F)'])
        df_hasil['AFER'] = df_hasil['|A - F|'] / df_hasil['Pendaftar Rill (A)']

        # Menghitung Rata-rata AFER
        rata_afer = df_hasil['AFER'].mean()

        # Tampilkan Hasil Statistik di atas grafik
        st.markdown("---")
        st.subheader("Hasil Analisis Akurasi")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Rata-rata AFER (Desimal)", value=f"{rata_afer:.6f}")
        with col2:
            st.metric(label="Rata-rata AFER (Persentase Error)", value=f"{rata_afer * 100:.4f}%")

        # Tampilkan Tabel Hasil Akhir
        st.subheader("Tabel Hasil Uji Prediksi")
        
        # Format persentase untuk kolom AFER agar rapi di UI
        df_tampilan = df_hasil.copy()
        df_tampilan['AFER'] = df_tampilan['AFER'].apply(lambda val: f"{val * 100:.2f}%")
        st.dataframe(df_tampilan, use_container_width=True)

        # --- PEMBUATAN GRAFIK MATPLOTLIB ---
        st.subheader("Visualisasi Grafik Perbandingan")
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Plot garis pendaftar asli dan hasil prediksi
        ax.plot(df_hasil['Tahun Ajaran'], df_hasil['Pendaftar Rill (A)'], marker='o', color='blue', label='Pendaftar Rill')
        ax.plot(df_hasil['Tahun Ajaran'], df_hasil['Hasil Prediksi (F)'], marker='s', color='red', label='Prediksi')

        ax.set_title('Perbandingan Jumlah Pendaftar Rill dan Hasil Prediksi', fontsize=14, fontweight='bold')
        ax.set_xlabel('Tahun Ajaran', fontsize=12)
        ax.set_ylabel('Jumlah Mahasiswa', fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(True, linestyle='--', alpha=0.7)

        # Tampilkan plot ke dalam interface Streamlit
        st.pyplot(fig)