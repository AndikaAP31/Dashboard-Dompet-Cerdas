import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set Konfigurasi Halaman
st.set_page_config(
    page_title="DompetCerdas AI Dashboard",
    page_icon=":material/account_balance:",
    layout="wide"
)

# --- GLOBAL CSS: Perbaiki Kontras Warna Teks pada Kotak Insight ---
st.markdown("""
<style>
/* Paksa warna teks putih di semua jenis alert/notification box */
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] ol li,
div[data-testid="stAlert"] ul li,
div[data-testid="stAlert"] strong,
div[data-testid="stAlert"] em,
div[data-testid="stAlert"] span {
    color: #ffffff !important;
}

/* Pastikan heading di dalam alert juga putih */
div[data-testid="stAlert"] h1,
div[data-testid="stAlert"] h2,
div[data-testid="stAlert"] h3,
div[data-testid="stAlert"] h4 {
    color: #ffffff !important;
}

/* Tambah padding agar insight box lebih lapang dan nyaman dibaca */
div[data-testid="stAlert"] {
    padding: 18px 22px !important;
    border-radius: 10px !important;
}
</style>
""", unsafe_allow_html=True)

# --- LOAD DATA LANGSUNG DARI CSV ---
@st.cache_data
def load_data():
    # Membaca langsung dari file CSV bersih Anda
    df = pd.read_csv('Dataset_Capstone_Project_Clean.csv')
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Tambahkan pengondisian jika kolom ini belum ada di CSV hasil pipeline
    df['month_name'] = df['timestamp'].dt.month_name()
    df['day_type'] = df['timestamp'].dt.dayofweek.apply(lambda x: 'Akhir Pekan' if x >= 5 else 'Hari Kerja')
    
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error(":material/error: File 'Dataset_Capstone_Project_Clean.csv' tidak ditemukan. Pastikan file berada di folder yang sama dengan dashboard.py")
    st.stop()

# --- SIDEBAR & NAVIGASI 2 FITUR ---
with st.sidebar:
    st.title(":material/account_balance: DompetCerdas AI")
    st.markdown("---")
    st.subheader("Navigasi Fitur")
    menu = st.radio(
        "Pilih Menu Utama:",
        [":material/bar_chart: Laporan Insight & Pertanyaan Bisnis (Global)", ":material/search: Eksplorasi Data Interaktif (Dinamis)"]
    )

# ==============================================================================
# FITUR 1: LAPORAN INSIGHT & KESIMPULAN PERTANYAAN BISNIS (STATIS / GLOBAL)
# ==============================================================================
if menu == ":material/bar_chart: Laporan Insight & Pertanyaan Bisnis (Global)":
    st.title(":material/bar_chart: Laporan Insight & Jawab Pertanyaan Bisnis")
    st.markdown("Halaman ini menyajikan analisis *Explanatory* makro tahun 2025 untuk menjawab 7 pertanyaan bisnis utama sesuai dengan hasil eksperimen pada *Notebook Data Pipeline*.")
    
    # KPI Global (Gunakan data murni dari df tanpa filter sidebar)
    # KPI Global (Gunakan data murni dari df tanpa filter sidebar)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total User Global", f"{df['user_id'].nunique()} Orang")
        
    with col2:
        # 1. Filter data pengeluaran tahun 2025
        df_spent_2025 = df[(df['transaction_type'] == 'pengeluaran') & (df['timestamp'].dt.year == 2025)]
        # 2. Hitung totalnya, lalu bagi dengan jumlah bulan unik yang ada di data (maksimal 12)
        total_spent_2025 = df_spent_2025['amount'].sum()
        num_months_spent = df_spent_2025['timestamp'].dt.month.nunique()
        avg_monthly_spent = total_spent_2025 / num_months_spent if num_months_spent > 0 else 0
        
        st.metric("Rata-rata Pengeluaran Bulanan (2025)", f"Rp {avg_monthly_spent:,.0f}")
        
    with col3:
        # 1. Filter data pemasukan tahun 2025
        df_inc_2025 = df[(df['transaction_type'] == 'pemasukan') & (df['timestamp'].dt.year == 2025)]
        # 2. Hitung totalnya, lalu bagi dengan jumlah bulan unik yang ada di data (maksimal 12)
        total_inc_2025 = df_inc_2025['amount'].sum()
        num_months_inc = df_inc_2025['timestamp'].dt.month.nunique()
        avg_monthly_inc = total_inc_2025 / num_months_inc if num_months_inc > 0 else 0
        
        st.metric("Rata-rata Pemasukan Bulanan (2025)", f"Rp {avg_monthly_inc:,.0f}")
        
    with col4:
        st.metric("Rata-rata User Defisit", "85%", delta="- Lifestyle Inflation", delta_color="inverse")
    st.markdown("---")
    
    # Implementasi 7 Pertanyaan Bisnis ke dalam Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Lifestyle & Konsumsi (Q1 & Q2)", 
        "Metode & Perilaku (Q3 & Q4)", 
        "Kesehatan Finansial (Q5 & Q6)", 
        "Analisis Pekerjaan (Q7)",
        ":material/target: Kesimpulan Parameter AI"
    ])
    
    with tab1:
        st.subheader("Analisis Pola Konsumsi dan Gaya Hidup")
        
        # ---------------------------------------------------------------------
        # Q1: Kategori pengeluaran dengan rata-rata proporsi bulanan tertinggi (SAMA PERSIS NOTEBOOK)
        # ---------------------------------------------------------------------
        st.markdown("#### **Q1: 10 Kategori Pengeluaran dgn Rata-rata Proporsi Bulanan Tertinggi (Usia 18-25 Tahun, Selama 2025)**")
        
        # Ekstrak month dan year dari dataframe utama
        df['month'] = df['timestamp'].dt.month
        df['year'] = df['timestamp'].dt.year

        # Filter data murni 2025
        df_q1 = df[(df['year'] == 2025) &
                   (df['user_age'] >= 18) &
                   (df['user_age'] <= 25) &
                   (df['transaction_type'] == 'pengeluaran')]

        if not df_q1.empty:
            # Hitung total pengeluaran per kategori di masing-masing bulan
            monthly_cat = df_q1.groupby(['month', 'category'])['amount'].sum().reset_index()

            # Hitung total pengeluaran keseluruhan di masing-masing bulan
            monthly_total = df_q1.groupby('month')['amount'].sum().reset_index().rename(columns={'amount': 'total_amount'})

            # Gabungkan dan hitung persentase proporsi
            monthly_prop = pd.merge(monthly_cat, monthly_total, on='month')
            monthly_prop['proporsi'] = (monthly_prop['amount'] / monthly_prop['total_amount']) * 100

            # Cari rata-rata proporsi dari seluruh bulan, urutkan dari terbesar, ambil Top 10
            avg_prop = monthly_prop.groupby('category')['proporsi'].mean().sort_values(ascending=False).head(10)

            # Gambar visualisasi persis seperti notebook
            fig1, ax1 = plt.subplots(figsize=(10, 5))
            sns.barplot(x=avg_prop.values, y=avg_prop.index, palette="viridis", ax=ax1)

            ax1.set_title('Rata-rata Proporsi Bulanan (%)\n(Usia 18-25 Tahun, Selama 2025)', fontsize=12, fontweight='bold', pad=10)
            ax1.set_xlabel('Rata-rata Proporsi Bulanan (%)', fontsize=10)
            ax1.set_ylabel('Kategori Pengeluaran', fontsize=10)

            # Menambahkan angka persentase di ujung masing-masing bar
            for p in ax1.patches:
                width = p.get_width()
                ax1.text(width + 0.5, p.get_y() + p.get_height()/2. + 0.1,
                         f'{width:.1f}%', ha="left", va="center", fontsize=9)

            ax1.set_xlim(0, max(avg_prop.values) * 1.15)
            plt.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1) # Bersihkan memori canvas plot
            
            st.success(f"""
            **Analisis Mendalam (Insight):**
            1. **Pendidikan Menjadi Prioritas Utama**: Kategori "Pendidikan" memiliki proporsi rata-rata pengeluaran tertinggi, yaitu sekitar 42,9% dari total pengeluaran bulanan. Hal ini menunjukkan bahwa kelompok usia 18–25 tahun masih sangat berfokus pada kebutuhan akademik, seperti biaya kuliah, kursus, pelatihan, maupun pembelian kebutuhan belajar lainnya.
            2. **Pengeluaran Rutin Masih Dominan**: Kategori "Kesehatan" sebesar 15,2% dan "Tagihan" sebesar 13,3% menempati posisi berikutnya setelah pendidikan. Ini mengindikasikan bahwa sebagian besar pengeluaran responden digunakan untuk kebutuhan rutin dan penting, seperti pembayaran listrik, internet, cicilan, hingga biaya kesehatan dan perawatan diri.  
            3. **Pengeluaran Non-Esensial Relatif Terkontrol**: Kategori "Hiburan" hanya mencapai sekitar 7,7%, sementara "Transportasi" sebesar 6,6%. Angka ini menunjukkan bahwa meskipun responden tetap mengalokasikan dana untuk gaya hidup dan mobilitas, porsinya masih berada di bawah kebutuhan utama seperti pendidikan dan tagihan.  
            4. **Pengeluaran Konsumsi Dasar Cenderung Rendah**: Kategori "Makanan" berada pada proporsi terendah, yaitu sekitar 2,4%. Hal ini dapat mengindikasikan bahwa sebagian responden masih tinggal bersama keluarga sehingga biaya makan tidak sepenuhnya ditanggung sendiri, atau terdapat prioritas pengeluaran lain yang dianggap lebih penting dibanding konsumsi harian.
            5. **Adanya Variasi Kebutuhan Lainnya**: Kategori "Lainnya" memiliki proporsi cukup besar, yaitu sekitar 11,9%. Ini menunjukkan adanya pengeluaran tambahan di luar kategori utama yang kemungkinan mencakup kebutuhan pribadi, keperluan sosial, maupun pengeluaran tidak terduga yang cukup memengaruhi kondisi finansial kelompok usia muda.
            """)
        else:
            st.warning("Data untuk segmentasi Q1 tidak ditemukan di dalam berkas CSV.")

        st.markdown("---")
        
 # ---------------------------------------------------------------------
        # Q2: Rasio Weekend vs Weekday Kategori Hiburan & Makanan (SAMA PERSIS NOTEBOOK)
        # ---------------------------------------------------------------------
        st.markdown("#### **Q2: Rasio Perbandingan Rata-rata Pengeluaran Harian Antara Akhir Pekan vs Hari Kerja**")
        
        # Normalisasi nama kategori menjadi huruf kecil dan bersihkan spasi
        df['category'] = df['category'].astype(str).str.strip().str.lower()

        # Filter data murni sesuai kriteria notebook Q2
        df_q2 = df[(df['year'] == 2025) &
                   (df['category'].isin(['hiburan', 'makanan'])) &
                   (df['transaction_type'] == 'pengeluaran')].copy()

        if not df_q2.empty:
            # Buat kolom penanda Hari Kerja vs Akhir Pekan
            df_q2['day_of_week'] = df_q2['timestamp'].dt.dayofweek
            df_q2['tipe_hari'] = np.where(df_q2['day_of_week'] >= 5, 'Akhir Pekan (Sabtu-Minggu)', 'Hari Kerja (Senin-Jumat)')

            # Hitung rata-rata pengeluaran per kategori dan tipe hari
            avg_daily_q2 = df_q2.groupby(['category', 'tipe_hari'])['amount'].mean().reset_index()

            # Visualisasi Grouped Bar Chart persis seperti di notebook
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            sns.barplot(
                data=avg_daily_q2,
                x='category',
                y='amount',
                hue='tipe_hari',
                hue_order=['Hari Kerja (Senin-Jumat)', 'Akhir Pekan (Sabtu-Minggu)'],
                palette="Set2",
                ax=ax2
            )

            ax2.set_title('Q2: Rata-rata Pengeluaran Harian: Akhir Pekan vs Hari Kerja\n(Kategori Hiburan & Makanan, Selama 2025)', fontsize=12, fontweight='bold', pad=15)
            ax2.set_xlabel('Kategori Pengeluaran', fontsize=10)
            ax2.set_ylabel('Rata-rata Pengeluaran (Rp)', fontsize=10)

            # Menambahkan label angka format Rupiah di atas bar chart
            for p in ax2.patches:
                height = p.get_height()
                if not np.isnan(height) and height > 0:
                    ax2.text(p.get_x() + p.get_width()/2., height + (height*0.02),
                            f'Rp {height:,.0f}', ha="center", va="bottom", fontsize=9)

            ax2.legend(title='Tipe Hari', loc='upper right')
            ax2.set_ylim(0, avg_daily_q2['amount'].max() * 1.25)
            plt.tight_layout()
            
            # Panggil fungsi resmi streamlit untuk menggambar chart ke halaman aplikasi
            st.pyplot(fig2)
            plt.close(fig2) # Bersihkan memori canvas plot
            
            # Tambahkan pembungkus laporan insight pendukung untuk Q2
            st.success("""
            **Analisis Mendalam (Insight):**
            1. **Pengeluaran Hiburan Lebih Tinggi pada Hari Kerja**: Kategori "Hiburan" menunjukkan rata-rata pengeluaran sebesar Rp 517.824 pada hari kerja, lebih tinggi dibandingkan akhir pekan yang sebesar Rp 492.416. Hal ini mengindikasikan bahwa responden tetap aktif melakukan pengeluaran hiburan di tengah aktivitas harian, kemungkinan untuk kebutuhan relaksasi setelah bekerja atau kuliah, seperti nongkrong, streaming, gaming, atau hiburan digital lainnya.
            2. **Pengeluaran Makanan Meningkat Signifikan Saat Akhir Pekan**: Pada kategori "Makanan", rata-rata pengeluaran akhir pekan mencapai sekitar Rp 180.504, jauh lebih tinggi dibandingkan hari kerja yang sebesar Rp 161.721. Kondisi ini menunjukkan adanya peningkatan aktivitas konsumsi makanan saat akhir pekan, seperti makan di luar, nongkrong di café, atau kegiatan sosial bersama teman dan keluarga.
            3. **Perbedaan Pola Konsumsi Berdasarkan Waktu**: Data memperlihatkan adanya perubahan prioritas pengeluaran antara hari kerja dan akhir pekan. Hari kerja cenderung memiliki pengeluaran hiburan yang lebih stabil dan tinggi, sedangkan akhir pekan didominasi oleh peningkatan pengeluaran konsumsi makanan. Hal ini mencerminkan pola gaya hidup usia muda yang menyesuaikan aktivitas dengan waktu luang yang dimiliki.
            4. **Akhir Pekan Mendorong Pengeluaran Sosial**: Kenaikan pengeluaran makanan pada akhir pekan dapat menjadi indikasi meningkatnya aktivitas sosial dan rekreasi. Responden kemungkinan memanfaatkan akhir pekan untuk berkumpul, berwisata ringan, atau mencoba tempat makan baru sehingga pengeluaran konsumsi menjadi lebih besar dibanding hari biasa.
            5. **Hiburan Menjadi Pengeluaran Konsisten**: Meskipun terjadi perbedaan antara akhir pekan dan hari kerja, kategori hiburan tetap memiliki nilai pengeluaran tertinggi pada kedua tipe hari. Hal ini menunjukkan bahwa hiburan telah menjadi bagian penting dari pola konsumsi generasi usia 18–25 tahun sebagai sarana menjaga keseimbangan antara aktivitas rutin dan kebutuhan rekreasi.
            """)
        else:
            st.warning("Data untuk segmentasi Q2 tidak ditemukan di dalam berkas CSV. Pastikan kolom 'category' berisi nilai 'hiburan' atau 'makanan'.")

    with tab2:
        st.subheader("Analisis Perilaku Finansial & Dampak Hutang")
        
        # ---------------------------------------------------------------------
        # Q3: Metode pembayaran dominan untuk transaksi di bawah Rp 50.000 (SAMA PERSIS NOTEBOOK)
        # ---------------------------------------------------------------------
        st.markdown("#### **Q3: Metode Pembayaran Dominan untuk Transaksi di Bawah Rp 50.000 (Usia 30-40 Tahun, Q1 2025)**")
        
        # Terapkan fungsi klasifikasi metode pembayaran berbasis NLP sederhana
        def get_payment_method(desc):
            desc = str(desc).lower()
            if any(x in desc for x in ['gopay','grabpay','shopeepay','ovo','dana','linkaja','e-wallet']):
                return 'E-Wallet'
            if any(x in desc for x in ['cash','tunai','uang']):
                return 'Cash'
            if any(x in desc for x in ['transfer','atm','virtual account','va']):
                return 'Transfer'
            if any(x in desc for x in ['kredit','cicilan','kartu']):
                return 'Kartu Kredit'
            return 'E-Wallet'  # default

        # Rekonstruksi kolom penanda waktu dan metode pembayaran sesuai notebook
        df['payment_method'] = df['description'].apply(get_payment_method)
        df['month'] = df['timestamp'].dt.month
        df['year'] = df['timestamp'].dt.year

        # Filter data murni (Tahun 2025, Bulan 1-3 (Q1), Usia 30-40, Amount < 50.000)
        df_q3 = df[(df['year'] == 2025) &
                   (df['month'].isin([1, 2, 3])) &
                   (df['user_age'] >= 30) &
                   (df['user_age'] <= 40) &
                   (df['amount'] < 50000)]

        if not df_q3.empty:
            # Hitung proporsi persentase per metode pembayaran
            payment_counts = df_q3['payment_method'].value_counts().reset_index()
            payment_counts.columns = ['payment_method', 'jumlah_transaksi']
            total_trx = payment_counts['jumlah_transaksi'].sum()
            payment_counts['persentase'] = (payment_counts['jumlah_transaksi'] / total_trx) * 100

            # Visualisasi menggunakan Horizontal Bar Chart persis seperti di notebook
            fig3, ax3 = plt.subplots(figsize=(10, 6))
            sns.barplot(data=payment_counts, x='persentase', y='payment_method', palette='magma', ax=ax3)

            ax3.set_title('Q3: Metode Pembayaran Dominan\n(Transaksi < Rp 50.000, Usia 30-40 thn, Q1 2025)', fontsize=12, fontweight='bold', pad=15)
            ax3.set_xlabel('Proporsi Penggunaan (%)', fontsize=10)
            ax3.set_ylabel('Metode Pembayaran', fontsize=10)

            # Menambahkan label persentase di ujung masing-masing bar
            for p in ax3.patches:
                width = p.get_width()
                ax3.text(width + 0.5, p.get_y() + p.get_height()/2. + 0.05,
                         f'{width:.1f}%', ha="left", va="center", fontsize=10, fontweight='bold')

            ax3.set_xlim(0, payment_counts['persentase'].max() * 1.15)
            plt.tight_layout()
            
            # Tampilkan ke halaman Streamlit
            st.pyplot(fig3)
            plt.close(fig3) # Bersihkan memori canvas plot
            
            # Penyajian Laporan Insight Mendalam menggunakan st.success
            st.success(f"""
            **Analisis Mendalam (Insight):**
            1. **E-Wallet Menjadi Metode Pembayaran Paling Dominan**: Sebagian besar transaksi bernilai di bawah Rp50.000 pada kelompok usia 30–40 tahun menggunakan metode E-Wallet, dengan proporsi mencapai sekitar 97,3%. Hal ini menunjukkan bahwa pembayaran digital telah menjadi pilihan utama untuk transaksi kecil karena dianggap lebih cepat, praktis, dan efisien dibanding metode pembayaran lainnya.
            2. **Penggunaan Kartu Kredit Sangat Rendah**: Metode pembayaran menggunakan Kartu Kredit hanya mencatat proporsi sekitar 2,4%. Rendahnya penggunaan ini mengindikasikan bahwa kartu kredit kurang menjadi pilihan utama untuk transaksi nominal kecil, kemungkinan karena pengguna lebih memilih metode pembayaran yang langsung memotong saldo tanpa proses kredit.
            3. **Transfer Bank Hampir Tidak Digunakan**: Metode Transfer memiliki proporsi paling kecil, yaitu hanya sekitar 0,3%. Hal ini menunjukkan bahwa transfer bank kurang efisien untuk transaksi kecil sehari-hari karena prosesnya dianggap lebih lambat dan tidak sepraktis penggunaan e-wallet.
            4. **Transaksi Nominal Kecil Sangat Dipengaruhi Kemudahan Teknologi**: Untuk transaksi di bawah Rp50.000, pengguna cenderung memilih metode pembayaran yang cepat dan minim proses tambahan. Hal ini memperlihatkan bahwa kenyamanan penggunaan teknologi finansial menjadi faktor utama dalam menentukan metode pembayaran sehari-hari.
            """)
        else:
            st.warning("Data transaksi mikro (< Rp 50.000) untuk segmen usia 30-40 tahun pada Q1 2025 tidak ditemukan di dalam berkas CSV.")
            
        st.markdown("---")
        
        # ---------------------------------------------------------------------
        # Q4: Selisih rata-rata pengeluaran kategori 'Hiburan' (SAMA PERSIS NOTEBOOK)
        # ---------------------------------------------------------------------
        st.markdown("#### **Q4: Perbandingan Rata-rata Pengeluaran Kategori 'Hiburan' Berdasarkan Status Kepemilikan Hutang**")
        
        # Filter data (Pastikan kategori menggunakan 'hiburan' huruf kecil sesuai transformasi Q2)
        df_q4 = df[(df['category'] == 'hiburan') & (df['transaction_type'] == 'pengeluaran')].copy()

        if not df_q4.empty:
            # Hitung rata-rata pengeluaran berdasarkan status hutang
            avg_hiburan_debt = df_q4.groupby('has_debt')['amount'].mean().reset_index()

            # Merapikan label status hutang agar enak dibaca (menangani boolean atau string)
            avg_hiburan_debt['has_debt_label'] = avg_hiburan_debt['has_debt'].astype(str).str.upper().map({
                'TRUE': 'Punya Hutang',
                'FALSE': 'Tidak Punya Hutang'
            })

            # Visualisasi (Bar Chart) vertikal persis seperti di notebook
            fig4, ax4 = plt.subplots(figsize=(8, 6))
            sns.barplot(data=avg_hiburan_debt, x='has_debt_label', y='amount', palette='Set1', ax=ax4)

            ax4.set_title('Q4: Rata-Rata Pengeluaran Hiburan\n(Pengguna Punya Hutang vs Tidak Punya Hutang)', fontsize=12, fontweight='bold', pad=15)
            ax4.set_xlabel('Status Hutang', fontsize=10)
            ax4.set_ylabel('Rata-rata Pengeluaran (Rp)', fontsize=10)

            # Menambahkan label angka format Rupiah di atas bar
            for p in ax4.patches:
                height = p.get_height()
                if not np.isnan(height):
                    ax4.text(p.get_x() + p.get_width()/2., height + (height*0.02),
                            f'Rp {height:,.0f}', ha="center", va="bottom", fontsize=11, fontweight='bold')

            ax4.set_ylim(0, avg_hiburan_debt['amount'].max() * 1.2)
            plt.tight_layout()
            
            # Tampilkan ke halaman Streamlit
            st.pyplot(fig4)
            plt.close(fig4) # Bersihkan memori canvas plot
            
            # Penyajian Laporan Insight Mendalam menggunakan st.success
            st.success(f"""
            **Analisis Mendalam (Insight):**
            1. **Pengguna Tanpa Hutang Memiliki Pengeluaran Hiburan Lebih Tinggi**: Responden yang tidak memiliki hutang mencatat rata-rata pengeluaran hiburan sebesar sekitar Rp 516.423, lebih tinggi dibandingkan responden yang memiliki hutang yaitu sekitar Rp 492.726. Hal ini menunjukkan bahwa kondisi finansial yang lebih longgar memungkinkan individu mengalokasikan dana lebih besar untuk kebutuhan rekreasi dan hiburan.
            2. **Hutang Berpengaruh terhadap Pola Konsumsi Hiburan**: Adanya selisih pengeluaran sekitar Rp 24 ribu mengindikasikan bahwa individu dengan hutang cenderung lebih berhati-hati dalam mengelola pengeluaran non-esensial. Prioritas keuangan mereka kemungkinan lebih difokuskan pada pembayaran cicilan atau kewajiban finansial dibandingkan aktivitas hiburan.
            3. **Kondisi Finansial Mempengaruhi Fleksibilitas Pengeluaran**: Pengguna tanpa hutang cenderung memiliki fleksibilitas lebih besar dalam membelanjakan uang untuk aktivitas rekreasi, sementara pengguna dengan hutang kemungkinan melakukan pengendalian anggaran yang lebih ketat. Hal ini mencerminkan hubungan antara stabilitas finansial dan perilaku konsumsi.
            """)
        else:
            st.warning("Data pengeluaran kategori 'hiburan' tidak ditemukan di dalam berkas CSV.")
    with tab3:
        st.subheader("Analisis Kesehatan Finansial & Defisit")
        
       # ---------------------------------------------------------------------
        # Q5: Apakah terdapat user yang memiliki transaksi pengeluaran overbudget (SAMA PERSIS NOTEBOOK)
        # ---------------------------------------------------------------------
        st.markdown("#### **Q5: Proporsi Status Keuangan Bulanan Pengguna (Analisis Overbudget vs Aman)**")
        
        # Ekstrak waktu dan filter hanya transaksi pengeluaran sesuai notebook
        df['month'] = df['timestamp'].dt.month
        df_q5 = df[df['transaction_type'] == 'pengeluaran'].copy()

        if not df_q5.empty:
            # Hitung total pengeluaran bulanan untuk setiap user
            monthly_expenses = df_q5.groupby(['user_id', 'month', 'user_income'])['amount'].sum().reset_index()

            # Buat kategori status: Overbudget vs Aman menggunakan np.where
            monthly_expenses['status'] = np.where(monthly_expenses['amount'] > monthly_expenses['user_income'],
                                                  'Overbudget (Bahaya)',
                                                  'Aman (Terkendali)')

            # Hitung jumlah kejadian untuk masing-masing status
            status_counts = monthly_expenses['status'].value_counts()

            # Visualisasi (Donut Chart) persis seperti di notebook
            fig5, ax5 = plt.subplots(figsize=(8, 8))

            # Menentukan warna (Hijau untuk Aman, Merah untuk Overbudget)
            color_map = {'Aman (Terkendali)': '#2ecc71', 'Overbudget (Bahaya)': '#e74c3c'}
            pie_colors = [color_map.get(val, '#3498db') for val in status_counts.index]

            # Membuat Pie Chart dasar pada objek ax5
            wedges, texts, autotexts = ax5.pie(
                status_counts, labels=status_counts.index, autopct='%1.1f%%',
                startangle=140, colors=pie_colors,
                wedgeprops={'edgecolor': 'white', 'linewidth': 3},
                textprops={'fontsize': 11, 'fontweight': 'bold'}
            )

            # Menambahkan lingkaran putih di tengah agar menjadi Donut Chart
            centre_circle = plt.Circle((0,0), 0.65, fc='white')
            ax5.add_artist(centre_circle)

            # Menambahkan teks di tengah donat untuk kesimpulan cepat
            total_kasus = len(monthly_expenses)
            ax5.text(0, 0, f'Total Data:\n{total_kasus} Bulan',
                     ha='center', va='center', fontsize=11, fontweight='bold', color='gray')

            ax5.set_title('Q5: Proporsi Status Keuangan Bulanan Pengguna\n(Apakah ada yang Overbudget?)', fontsize=13, fontweight='bold', pad=20)
            plt.tight_layout()
            
            # Tampilkan ke halaman Streamlit
            st.pyplot(fig5)
            plt.close(fig5) # Bersihkan memori canvas plot
            
            # Penyajian Laporan Insight Mendalam menggunakan st.success
            st.success(f"""
            **Analisis Mendalam (Insight):**
            1. **Mayoritas Pengguna Mengalami Overbudget**: Sebanyak 93,7% data bulanan pengguna berada pada kategori Overbudget (Bahaya). Hal ini menunjukkan bahwa sebagian besar pengguna memiliki pengeluaran yang melebihi batas kemampuan atau anggaran keuangan bulanannya. Kondisi ini dapat menjadi indikasi rendahnya kontrol pengeluaran atau tingginya kebutuhan konsumsi sehari-hari.
            2. **Hanya Sebagian Kecil Pengguna Memiliki Keuangan Terkendali**: Pengguna dengan status Aman (Terkendali) hanya mencapai sekitar 6,3%. Artinya, kurang dari sepertiga pengguna mampu menjaga keseimbangan antara pemasukan dan pengeluaran secara konsisten setiap bulan.
            3. **Risiko Finansial pada Kelompok Usia Produktif**: Tingginya proporsi overbudget menunjukkan adanya potensi risiko finansial pada kelompok pengguna, seperti kesulitan menabung, meningkatnya ketergantungan pada hutang, hingga rendahnya kesiapan dana darurat. Hal ini cukup penting diperhatikan terutama pada usia produktif yang seharusnya mulai membangun stabilitas finansial jangka panjang.
            """)
        else:
            st.warning("Data transaksi pengeluaran tidak ditemukan di dalam berkas CSV.")
            
        st.markdown("---")
        
        # ---------------------------------------------------------------------
        # Q6: Apakah pengguna dengan pemasukan non-gaji memiliki saving ratio lebih baik? (SAMA PERSIS NOTEBOOK)
        # ---------------------------------------------------------------------
        st.markdown("#### **Q6: Purata Peratusan Tabungan (Saving Ratio) Antara Pengguna Hanya Gaji vs Ada Pendapatan Tambahan**")
        
        # Bersihkan teks kategori terlebih dahulu agar seragam
        df['category'] = df['category'].astype(str).str.strip().str.lower()

        # Hitung total pemasukan dan pengeluaran per user menggunakan pivot_table
        user_finances = df.pivot_table(index='user_id',
                                       columns='transaction_type',
                                       values='amount',
                                       aggfunc='sum',
                                       fill_value=0).reset_index()

        # Antisipasi jika ada jenis transaksi yang tidak lengkap
        if 'pemasukan' not in user_finances.columns: user_finances['pemasukan'] = 0
        if 'pengeluaran' not in user_finances.columns: user_finances['pengeluaran'] = 0

        # Hitung Saving Ratio: (Pemasukan - Pengeluaran) / Pemasukan
        user_finances['saving_ratio'] = np.where(
            user_finances['pemasukan'] > 0,
            (user_finances['pemasukan'] - user_finances['pengeluaran']) / user_finances['pemasukan'],
            0
        )

        # Ubah ke dalam bentuk persentase (%)
        user_finances['saving_ratio_pct'] = user_finances['saving_ratio'] * 100

        # Klasifikasikan Tipe Pendapatan User
        df_income = df[df['transaction_type'] == 'pemasukan'].copy()

        def check_income_type(categories):
            cats = [c for c in categories if c != 'nan' and pd.notna(c)]
            if any(c != 'gaji' for c in cats):
                return 'Ada Pendapatan Tambahan\n(Non-Gaji)'
            return 'Hanya Bergantung Gaji'

        if not df_income.empty:
            user_income_type = df_income.groupby('user_id')['category'].apply(check_income_type).reset_index()
            user_income_type.rename(columns={'category': 'tipe_pendapatan'}, inplace=True)

            # Gabungkan Data finansial dengan tipe pendapatan
            df_q6 = pd.merge(user_finances, user_income_type, on='user_id', how='inner')

            if not df_q6.empty:
                # Hitung Rata-Rata Tabungan untuk masing-masing kelompok
                avg_saving = df_q6.groupby('tipe_pendapatan')['saving_ratio_pct'].mean().reset_index()

                # Visualisasi (Bar Chart Sederhana) vertikal persis seperti di notebook
                fig6, ax6 = plt.subplots(figsize=(8, 6))
                sns.barplot(data=avg_saving, x='tipe_pendapatan', y='saving_ratio_pct', palette='viridis', ax=ax6)

                ax6.set_title('Q6: Purata Peratusan Tabungan (Saving Ratio)\nHanya Gaji vs Ada Pendapatan Tambahan', fontsize=12, fontweight='bold', pad=15)
                ax6.set_xlabel('Kategori Pendapatan Pengguna', fontsize=10)
                ax6.set_ylabel('Purata Tabungan (%)', fontsize=10)

                # Tambahkan label peratusan dengan jelas di atas setiap tiang
                for p in ax6.patches:
                    height = p.get_height()
                    ax6.text(p.get_x() + p.get_width()/2., height + 1,
                            f'{height:.1f}%', ha="center", va="bottom", fontsize=11, fontweight='bold')

                ax6.set_ylim(0, avg_saving['saving_ratio_pct'].max() * 1.25)
                plt.tight_layout()
                
                # Tampilkan ke halaman Streamlit
                st.pyplot(fig6)
                plt.close(fig6) # Bersihkan memori canvas plot
                
                # Penyajian Laporan Insight Mendalam menggunakan st.success
                st.success(f"""
                **Analisis Mendalam (Insight):**
                1. **Defisit Tabungan yang Ekstrem**: Kategori pengguna dengan "Ada Pendapatan Tambahan (Non-Gaji)" mencatatkan rata-rata persentase tabungan (saving ratio) yang sangat negatif, yakni mencapai -145.5%. Hal ini menunjukkan bahwa total pengeluaran mereka membengkak hingga jauh melampaui total pendapatan yang mereka terima.
                2. **Ketergantungan pada Utang atau Dana Darurat**: Dengan rasio tabungan minus lebih dari 100%, dapat diindikasikan bahwa kelompok ini hidup dalam kondisi "besar pasak daripada tiang". Untuk menutupi selisih pengeluaran tersebut, mereka kemungkinan besar sangat bergantung pada pinjaman (kartu kredit, pinjaman online/paylater), menguras tabungan masa lalu, atau mengandalkan subsidi/bantuan dari keluarga.
                3. **Tingkat Kerentanan Finansial yang Berbahaya**: Angka defisit -145.5% mencerminkan kondisi kesehatan finansial yang sangat tidak sehat dan rentan (highly vulnerable). Jika pola pengeluaran ini terus berlanjut tanpa adanya restrukturisasi keuangan yang drastis, kelompok pengguna ini berisiko tinggi terperangkap dalam jebakan utang jangka panjang.
                """)
            else:
                st.warning("Penggabungan data profil tipe pendapatan tidak menghasilkan rekaman data.")
        else:
            st.warning("Data transaksi dengan tipe pemasukan tidak ditemukan di dalam berkas CSV.")
    with tab4:
        st.subheader("Analisis Akumulasi Surplus Berdasarkan Profesi")
        
        # ---------------------------------------------------------------------
        # Q7: 10 Profesi dengan Sisa Tabungan Tahunan Tertinggi 2025 (SAMA PERSIS NOTEBOOK)
        # ---------------------------------------------------------------------
        st.markdown("#### **Q7: 10 Profesi dengan Rata-rata Sisa Tabungan Tahunan Tertinggi Selama Tahun 2025**")
        
        # 1. Filter data tahun 2025
        df['year'] = df['timestamp'].dt.year
        df_2025 = df[df['year'] == 2025].copy()

        if not df_2025.empty:
            # 2. Hitung total pemasukan & pengeluaran tiap user menggunakan pivot_table
            user_finances_25 = df_2025.pivot_table(
                index=['user_id', 'job'],
                columns='transaction_type',
                values='amount',
                aggfunc='sum',
                fill_value=0
            ).reset_index()

            # Antisipasi kolom kosong
            if 'pemasukan' not in user_finances_25.columns:
                user_finances_25['pemasukan'] = 0

            if 'pengeluaran' not in user_finances_25.columns:
                user_finances_25['pengeluaran'] = 0

            pemasukan_num = pd.to_numeric(user_finances_25['pemasukan'], errors='coerce').fillna(0)
            pengeluaran_num = pd.to_numeric(user_finances_25['pengeluaran'], errors='coerce').fillna(0)

            user_finances_25['sisa_uang'] = pemasukan_num - pengeluaran_num

            # 4. Ambil Top 10 profesi dengan rata-rata sisa uang tertinggi
            top_10_jobs = (
                user_finances_25
                .groupby('job')['sisa_uang']
                .mean()
                .sort_values(ascending=False) # Juara 1 tetap berada di posisi paling atas
                .head(10)
                .reset_index()
            )

            if not top_10_jobs.empty:
                # 5. Visualisasi Bar Chart Horizontal persis seperti di notebook
                fig7, ax7 = plt.subplots(figsize=(13, 7))

                sns.barplot(
                    data=top_10_jobs,
                    x='sisa_uang',
                    y='job',
                    palette='Greens_r',
                    ax=ax7
                )

                # Judul & Konfigurasi Sumbu
                ax7.set_title('10 Profesi dengan Sisa Tabungan Tahunan Tertinggi (2025)', fontsize=14, fontweight='bold', pad=20)
                ax7.set_xlabel('')
                ax7.set_ylabel('')

                # 6. Tambahkan Label Nominal Rupiah Juta (Ganti titik menjadi koma)
                max_val = top_10_jobs['sisa_uang'].max()

                for p in ax7.patches:
                    width = p.get_width()

                    juta = width / 1_000_000
                    teks = f"Rp {juta:.1f} Juta".replace('.', ',')

                    ax7.text(
                        width + max_val * 0.015,
                        p.get_y() + p.get_height()/2,
                        teks,
                        va='center',
                        fontsize=10,
                        fontweight='bold',
                        color='darkgreen'
                    )

                # 7. Styling Grafik Pendukung
                ax7.xaxis.grid(True, linestyle='--', alpha=0.3)
                ax7.set_axisbelow(True)
                sns.despine(left=True, bottom=True, ax=ax7)

                # Samakan parameter font yticks dan sembunyikan xticks
                ax7.tick_params(axis='y', labelsize=11)
                ax7.set_xticks([])
                ax7.set_xlim(0, max_val * 1.22)
                plt.tight_layout()
                
                # Tampilkan ke halaman Streamlit
                st.pyplot(fig7)
                plt.close(fig7) # Bersihkan memori canvas plot
                
                # Penyajian Laporan Insight Mendalam menggunakan st.success
                st.success(f"""
                **Analisis Mendalam (Insight):**
                1. **Beban Defisit Terberat Menghantam Pekerja Kelas Menengah ke Bawah**: Berbeda dari tren data sebelumnya, defisit terbesar (angka minus paling dalam) pada data ini justru dialami oleh profesi dengan standar upah yang umumnya tidak setinggi eksekutif. Penjahit mencatat rekor minus terparah (Rp -269,6 Juta), disusul oleh Accounting (Rp -267,5 Juta), Customer Service (Rp -265,3 Juta), dan Buruh Pabrik (Rp -265,2 Juta). Hal ini sangat mengkhawatirkan karena mengindikasikan kelompok rentan ini memikul beban utang atau biaya hidup yang sangat tidak proporsional dibandingkan kapasitas pemasukan riil mereka.
                2. **Pekerja Berpendapatan Tinggi Memiliki Bantalan yang Sedikit Lebih Baik**: Posisi teratas dengan "tabungan tertinggi" (dalam arti defisit yang paling kecil) kini ditempati oleh UI/UX Designer (Rp -245,1 Juta) dan Dokter Spesialis (Rp -251,2 Juta). Meskipun defisit ratusan juta ini tetap mencerminkan krisis finansial yang parah, pemasukan mereka yang secara umum lebih besar kemungkinan memberikan sedikit bantalan (buffer) sehingga total minus mereka tertahan agar tidak jatuh separah kelompok pekerja kerah biru.
                3. **Krisis Kesehatan Finansial Lintas Kelas Sosial**: Data ini melukiskan gambaran yang cukup mengkhawatirkan karena kerentanan finansial terjadi secara merata di semua lapisan masyarakat. Dari pekerja kerah biru (Cleaning Service, Pelayan Restoran, Penjahit) hingga profesional kerah putih (Akuntan, Data Scientist, Pengacara), tidak ada satupun yang mencatatkan surplus kas. Kondisi minus ratusan juta ini mengindikasikan bahwa masalah utamanya bukan sekadar besaran gaji, melainkan pola konsumsi yang tidak sehat, tekanan inflasi biaya hidup di tahun 2025, serta besarnya ketergantungan masyarakat pada utang konsumtif untuk membiayai gaya hidup.
                """)
            else:
                st.warning("Perhitungan rata-rata top 10 profesi tidak menghasilkan data.")
        else:
            st.warning("Data transaksi tahun 2025 tidak ditemukan di dalam berkas CSV.")

    with tab5:
        st.subheader(":material/target: Pemetaan Hasil Explanatory Menjadi Parameter Model AI")
        st.info("Temuan data konkrit pada 7 Pertanyaan Bisnis (Explanatory Analysis) di atas digunakan sebagai landasan fitur latih (*training features*) maupun parameter dasar (*rule-based parameters*) bagi 4 komponen cerdas sistem:")
        
        st.markdown("""
        * :material/bolt: **AI Predictive Spending:** Mengintegrasikan tren musiman biaya gaya hidup dan makanan di hari libur (Hasil temuan **Q1 & Q2**).
        * :material/label: **AI Auto-Categorization:** Optimasi penanganan entri transaksi kas mikro bernilai kecil berdasarkan profil demografi usia (Hasil temuan **Q3**).
        * :material/trending_down: **AI Financial Health Scoring:** Menghitung rasio kesehatan finansial berdasarkan durasi akumulasi defisit dan indeks inflasi gaya hidup (Hasil temuan **Q5 & Q6**).
        * :material/security: **AI Anomaly & Fraud Detection:** Mendeteksi anomali pengeluaran hiburan tidak rasional yang tidak sebanding dengan kapasitas pelunasan kewajiban/hutang (Hasil temuan **Q4**).
        """)

# ==============================================================================
# FITUR 2: EKSPLORASI DATA INTERAKTIF (DINAMIS)
# ==============================================================================
elif menu == ":material/search: Eksplorasi Data Interaktif (Dinamis)":
    st.title(":material/search: Fitur Eksplorasi Data Dinamis")
    st.markdown("Gunakan panel kontrol di sebelah kiri untuk menyaring data secara langsung (*real-time*).")
    
    # Filter Interaktif di Sidebar Khusus Halaman Ini
    st.sidebar.markdown("---")
    st.sidebar.subheader(":material/tune: Panel Kontrol Eksplorasi")
    
    all_jobs = sorted(df['job'].dropna().unique())
    selected_jobs = st.sidebar.multiselect("Pilih Profesi Pekerjaan:", options=all_jobs, default=all_jobs[:5])
    
    age_min, age_max = int(df['user_age'].min()), int(df['user_age'].max())
    selected_age = st.sidebar.slider("Rentang Usia Pengguna:", age_min, age_max, (18, 50))
    
    debt_option = st.sidebar.radio("Status Kepemilikan Hutang:", ["Semua", "Memiliki Hutang", "Tidak Memiliki Hutang"])
    
    # Terapkan Filter ke DataFrame
    filtered_df = df[
        (df['job'].isin(selected_jobs)) & 
        (df['user_age'] >= selected_age[0]) & 
        (df['user_age'] <= selected_age[1])
    ]
    
    if debt_option == "Memiliki Hutang":
        filtered_df = filtered_df[filtered_df['has_debt'] == True]
    elif debt_option == "Tidak Memiliki Hutang":
        filtered_df = filtered_df[filtered_df['has_debt'] == False]
        
    # --- TAMPILKAN GRAFIK EKSPLORASI HASIL FILTER ---
    st.subheader(f":material/filter_alt: Hasil Filter Visualisasi ({len(filtered_df)} Transaksi Ditemukan)")
    
    col_exp1, col_exp2 = st.columns(2)
    
    with col_exp1:
        st.markdown("##### **Distribusi Nominal Transaksi Segmen Terpilih**")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(data=filtered_df, x='amount', kde=True, color='purple', ax=ax)
        ax.set_yscale('log') # Menggunakan skala logaritmik jika sebaran rentang nominal sangat lebar
        st.pyplot(fig)
        
    with col_exp2:
        st.markdown("##### **Total Pengeluaran per Kategori**")
        df_exp_cat = filtered_df[filtered_df['transaction_type'] == 'pengeluaran'].groupby('category')['amount'].sum().reset_index()
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=df_exp_cat, x='amount', y='category', palette='magma', ax=ax)
        st.pyplot(fig)
        
    # Tampilkan Tabel Data Mentah Terfilter
    st.markdown("---")
    st.subheader(":material/table_chart: Ringkasan Tabel Data Terfilter")
    st.dataframe(filtered_df, use_container_width=True)