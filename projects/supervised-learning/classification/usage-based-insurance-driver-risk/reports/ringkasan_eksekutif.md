# Ringkasan Eksekutif: Telematics untuk Asuransi Kendaraan Bermotor di Indonesia

**Untuk:** Direksi / Kepala Lini Kendaraan Bermotor, Aktuaris, Underwriting, Klaim, dan Tim Data
**Keputusan yang diminta:** menyetujui **pilot telematics berbasis smartphone selama 6-12 bulan**. Harga tetap di dalam
rentang tarif OJK; nilainya diambil dari seleksi risiko, pencegahan klaim, dan underwriting.

---

## 1. Pertanyaan bisnis

Apakah data cara mengemudi (seberapa jauh, kapan, dan bagaimana nasabah mengemudi) memprediksi **klaim** lebih baik
daripada faktor tarif yang sudah dipakai asuradur? Berapa nilainya bagi asuradur kendaraan di Indonesia yang tarifnya
dibatasi rentang OJK?

## 2. Jawaban singkat

**Telematics menggandakan kemampuan memeringkat risiko klaim**: Gini naik dari 0,27 ke 0,56 dengan model GLM
yang sama. Karena tarif dibatasi OJK, sebagian besar nilainya datang dari **siapa yang diasuransikan dan bagaimana mereka
mengemudi, bukan dari harga**.

## 3. Konteks pasar

- Premi asuransi kendaraan bermotor 2024 sekitar **Rp 20,1 triliun** (AAUI).
- Rasio klaim lini kendaraan hingga kuartal III 2025 sekitar **40 %** (klaim Rp 5,63 T dari premi Rp 14,11 T).
- Tarif premi diatur dalam **SEOJK 6/SEOJK.05/2017** dengan batas bawah dan atas per kategori dan wilayah.
  Contoh yang dipakai di proyek ini adalah 3,82 %-4,20 %; tabel lengkap perlu diverifikasi.
- Produk telematics sudah mulai ada di Indonesia, sehingga risiko seleksi (*adverse selection*) bagi asuradur tanpa data ini nyata.

## 4. Temuan utama

| Temuan | Angka | Artinya bagi asuradur |
|---|---:|---|
| Gini frekuensi klaim, faktor tradisional → + telematics | **0,27 → 0,56** | Kemampuan membedakan nasabah berisiko naik dua kali lipat |
| Frekuensi klaim 10 % paling berisiko vs 10 % paling aman | **×53** | Dalam satu sel tarif, risikonya sangat berbeda |
| Pengereman keras berlipat dua | **klaim ×1,34** | Perilaku yang bisa diubah lewat coaching |
| Gender sebagai faktor tarif | **tidak diperlukan** | Tarif lebih adil tanpa kehilangan akurasi |
| Tanpa skor kredit (umumnya tidak tersedia di Indonesia) | **hanya −0,013 Gini** | Model tetap layak dipakai di Indonesia |
| Rasio klaim 20 % paling berisiko dengan satu tarif | **124 %** | Rugi di setiap polis; disubsidi kelompok paling aman (5 %) |
| Harga telematics di dalam rentang OJK | premi berubah maks. **±3,8 %**; rasio klaim kuintil paling berisiko 124 % → 119 % | Harga saja tidak cukup |

## 5. Tiga sumber nilai di luar harga

1. **Seleksi risiko.** Jika pesaing memakai telematics dan 50 % pengemudi aman pindah, rasio klaim asuradur tanpa data
   naik dari 40 % ke **49 %** (pada 10 % / 25 % perpindahan: 41,5 % / 44,3 %).
2. **Pencegahan klaim (coaching).** Jika pengereman dan akselerasi keras turun 10 % / 20 % / 30 % pada 20 % nasabah
   paling berisiko, klaim portofolio turun 2,4 % / 5,0 % / 7,7 %, atau sekitar
   **Rp 10 / 20 / 31 miliar per tahun untuk setiap Rp 1 triliun premi**. Ini skenario dari model; efek nyata harus diuji dengan kelompok kontrol.
3. **Underwriting dan produk.** Peninjauan perpanjangan untuk desil paling berisiko, penyesuaian *own risk*, program
   reward/cashback untuk pengemudi aman, dan produk berbasis kilometer.

## 6. Mengapa angka ini bisa dipercaya

- **Data dari paper ilmiah** (So, Boucher & Valdez, *Risks* 2021): 100.000 polis dengan klaim, disintesis dari portofolio UBI nyata di Kanada.
- **Jebakan evaluasi ditemukan dan diperbaiki.** Data dibuat dengan SMOTE, sehingga nasabah yang klaim saling berdekatan.
  Validasi dilakukan per cluster, dan dengan cara ini keunggulan machine learning atas GLM menyusut dari 0,13 menjadi 0,03 Gini.
- **Metrik aktuaria:** deviance Poisson, Gini/Lorenz, kalibrasi per desil (rasio observasi/prediksi 0,89-1,11), double lift, dan interval kepercayaan bootstrap.
- **Mereplikasi tiga studi:** Verbelen dkk. (2018), Guillen dkk. (2021), dan Gao, Wang & Wüthrich (2021).
- **Model tarif transparan:** GLM Poisson yang setiap faktornya adalah relativitas tarif, sehingga mudah ditinjau aktuaris dan regulator.

## 7. Risiko dan tata kelola

| Risiko | Mitigasi |
|---|---|
| Data sintetis dan berasal dari Kanada | Pakai hanya selisih relatif; kalibrasi ulang dengan klaim lokal dari pilot |
| Data pribadi (UU PDP No. 27/2022) | Persetujuan eksplisit (opt-in), pembatasan tujuan, minimisasi data, hak menarik persetujuan |
| Rentang tarif OJK | Harga hanya di dalam rentang; reward pengemudi aman di luar harga |
| Sepeda motor dan kondisi lalu lintas Indonesia | Pilot mencakup segmen lokal; model dilatih ulang |
| Efek coaching dan perpindahan nasabah adalah asumsi | Pilot dengan desain acak (A/B) |

## 8. Peta jalan

| Fase | Cakupan | Kriteria lanjut |
|---|---|---|
| **1. Persiapan (bulan 0-2)** | Aplikasi telematics smartphone, alur persetujuan PDP, 2.000-5.000 polis sukarela | Jumlah peserta dan kualitas data |
| **2. Pilot (bulan 3-12)** | Skor mengemudi; coaching acak untuk kelompok paling berisiko | Penurunan kejadian/klaim terukur dibanding kontrol |
| **3. Tarif & produk (bulan 12+)** | GLM dikalibrasi ulang dengan klaim lokal; harga di dalam rentang OJK; reward di luar harga | Persetujuan aktuaria dan kepatuhan |

---

*Rincian:* [README](../README.md) · [Executive Summary (English)](executive_summary.md) · [Model Card](model_card.md) ·
[Slide (PDF)](executive_summary_deck.pdf) · [Notebook bisnis Indonesia](../notebooks/18_indonesia_business_case.ipynb)

*Disusun oleh Annisa Utama Berliana.*
