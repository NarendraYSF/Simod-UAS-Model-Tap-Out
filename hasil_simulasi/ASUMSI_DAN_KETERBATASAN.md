# Asumsi dan keterbatasan model

## Yang diturunkan langsung dari data
- Satuan waktu layanan adalah detik (angka 3 sampai 40 tidak masuk akal sebagai menit untuk proses keluar gerbang).
- Waktu layanan adalah durasi sejak kendaraan berada di posisi terdepan sampai keluar. Model memakai definisi yang sama.
- Durasi sesi dibaca dari label sesi (mis. 10.00 - 11.00 = 3600 s).
- Nilai di bawah `min_plausible_s` (default 1 detik) dikeluarkan dan dicatat di `01_validasi_data.csv`.

## Yang TIDAK ada di CSV dan harus dikonfirmasi (parameter di `00_parameter_model.csv` atau `--config`)
1. **Proses kedatangan.** CSV tidak memuat waktu kedatangan. Dipakai proses Poisson dengan laju turunan dari
   jumlah observasi per sesi. Ini batas bawah (data sudah dibersihkan dan jumlah selesai-dilayani, bukan kedatangan).
   Analisis sensitivitas laju (`07_sensitivitas_laju.csv`) disediakan untuk menutup ketidakpastian ini.
2. **Jumlah jalur per sesi.** Default Sesi 1 dan 2: 1 Karcis + 1 RFID, Sesi 3: 2 Karcis + 1 RFID. Konsisten dengan
   batas bawah dari data (total waktu layanan Karcis Selasa Sesi 3 melebihi 3600 s sehingga butuh minimal 2 jalur),
   tetapi tetap asumsi.
3. **Pemilihan tipe gerbang.** Independen antar kendaraan dengan peluang RFID = proporsi RFID pada data sel tersebut.
4. **Perilaku jalur.** Jalur sejenis memakai join-the-shortest-queue, FIFO, tanpa balking dan jockeying.
5. **Kondisi awal.** Sesi dimulai kosong (`initial_queue` = 0) kecuali diubah.
6. **Skenario Full RFID dan Full Karcis.** Jumlah jalur total tetap. Diasumsikan waktu layanan RFID (atau Karcis)
   yang teramati berlaku untuk seluruh populasi kendaraan.

## Catatan interpretasi
- Perbandingan teknologi yang adil adalah **Full RFID vs Full Karcis**: keduanya memakai jumlah jalur total yang sama
  dan sama-sama menyatukan beban pada jalur sejenis. Selisih terhadap As-Is mencampur efek teknologi dengan efek
  penyatuan antrian (pooling) karena pada As-Is kendaraan Karcis tidak boleh memakai jalur RFID dan sebaliknya.
- Distribusi layanan dibuat per sel (hari x sesi x gerbang) karena uji statistik (`04_uji_statistik.csv`)
  menunjukkan perbedaan antar hari dan antar sesi pada sebagian sel.
- Waktu layanan diasumsikan i.i.d. dalam sel. Bandingkan `lag1_autokorelasi` dengan `batas_lag1_95` di
  `01_validasi_data.csv`: pada sel yang melebihi batas, autokorelasi positif yang diabaikan membuat waktu tunggu
  simulasi cenderung sedikit terlalu rendah. Urutan baris pada CSV juga terputus oleh sel kosong.
- Distribusi empiris dipakai (resampling nilai teramati) bila tidak ada kandidat parametrik yang lolos uji KS
  bootstrap. Rata-rata dan momen kedua model sama persis dengan data.
- Utilisasi (`util`) diukur pada jendela [0, T] sehingga sedikit di bawah beban tawaran (`load`) bila antrian
  tersisa setelah T. `overtime_s` adalah lama pengosongan antrian setelah sesi berakhir.

## Keterbatasan validasi
- CSV tidak berisi data keluaran (panjang antrian atau waktu tunggu terukur), sehingga validasi keluaran terhadap
  sistem nyata tidak dapat dilakukan. Yang tersedia: verifikasi mesin (`08_verifikasi_mesin.csv`), validasi input
  (uji kecocokan distribusi) dan cek konsistensi kalibrasi (`09_cek_kalibrasi.csv`).
- Sel dengan sampel kecil (mis. RFID Sesi 1) memberi estimasi parameter yang kurang presisi.
