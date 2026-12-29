# Prediksi Tujuh Liga Eropa

Peluang menang, seri, dan kalah untuk Liga Inggris, La Liga, Serie A, Bundesliga, Ligue 1, Eredivisie, dan Primeira Liga.

Website: https://nflaziz.github.io/Tes-Hoki/

## Pembaruan

Website diperbarui otomatis setiap hari sekitar pukul 17.07, 20.07, 23.07, dan 01.07 WIB. Untuk memperbarui kapan saja, buka **Actions > Perbarui prediksi > Run workflow**.

Tombol **Perbarui data** di website menjalankan proses yang sama. Tombol ini memakai kunci GitHub milik pemilik (hanya repo ini, izin Actions: Read and write) yang disimpan di browser. Jangan pernah menaruh kunci di dalam repo.

Kalau data tidak lengkap atau hasilnya janggal, proses berhenti dan website lama tetap tampil.

## Isi

- `index.html`: website, ditulis ulang di tiap pembaruan. Jangan diedit langsung.
- `pembaruan/templat.html`: tampilan website. Ubah di sini.
- `aset/`: huruf Sofia Sans (SIL OFL). AutoAnimate (MIT) disimpan langsung di dalam templat, jadi website tidak memuat kode dari server lain.
- `pembaruan/perbarui.py`: mengambil data, melatih model, dan menulis website.
- `pembaruan/catatan.json`: prediksi terakhir sebelum tiap laga dimulai, beserta hasilnya. Jangan diedit.
- `pembaruan/arsip/`: riwayat perubahan odds per musim. Hanya bertambah, tidak ditimpa.
- `pembaruan/parlay.json`: parlay harian dari menu Pilihan.
- `pembaruan/belajar.py`: menilai hasil nyata dan mengoreksi peluang kalau terbukti lebih baik. Statusnya di `pembaruan/belajar.json`.
- `pembaruan/skor.py`: perkiraan skor dari odds over/under.
- `pembaruan/nama_tim.py`: padanan nama tim antar sumber data.
- `.github/workflows/perbarui.yml`: jadwal.

## Cara kerja model

Model sendiri terdiri dari Dixon-Coles dari gol, Dixon-Coles dari campuran gol, xG, dan tembakan, serta Elo.

Peluang utama berasal dari odds bandar yang dikoreksi, ditambah model sendiri dengan bobot yang dihitung ulang tiap pembaruan. Saat dipasang, bobot model adalah nol karena tidak menambah ketepatan. Laga yang belum punya odds memakai model sendiri saja. Kelelahan dan susunan pemain sudah diuji, tetapi tidak memperbaiki prediksi.

## Sumber data

Football-Data.co.uk (hasil, tembakan, odds, xG musim ini), ESPN (jadwal dan odds terbaru), Understat lewat xGTables (xG 2017-18 sampai 2025-26), dan Fantasy Premier League (pemain dan jadwal Liga Inggris).

Prediksi ini bahan analisis. Dalam pengujian, ketepatannya setara dengan favorit bandar, bukan lebih baik.
