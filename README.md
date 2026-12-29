# Prediksi Tujuh Liga Eropa

Peluang menang, seri, dan kalah untuk Liga Inggris, La Liga, Serie A, Bundesliga, Ligue 1, Eredivisie, dan Primeira Liga.

Website: https://nflaziz.github.io/Tes-Hoki/

## Pembaruan

Website diperbarui otomatis setiap Selasa dan Jumat sekitar pukul 12.07 WIB. Untuk memperbarui kapan saja, buka **Actions > Perbarui prediksi > Run workflow**.

Kalau data tidak lengkap atau hasilnya janggal, proses berhenti dan website lama tetap tampil.

## Isi

- `index.html`: website, ditulis ulang di tiap pembaruan. Jangan diedit langsung.
- `pembaruan/templat.html`: tampilan website. Ubah di sini.
- `pembaruan/perbarui.py`: mengambil data, melatih model, dan menulis website.
- `pembaruan/nama_tim.py`: padanan nama tim antar sumber data.
- `.github/workflows/perbarui.yml`: jadwal.

## Sumber data

Football-Data.co.uk (hasil, tembakan, odds), ESPN (jadwal), dan Fantasy Premier League (pemain dan jadwal Liga Inggris).

Prediksi ini bahan analisis. Dalam pengujian, model belum mengalahkan favorit bandar.
