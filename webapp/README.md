# Web demo: segmentasi area kebakaran dan estimasi luas

Antarmuka web (Gradio) untuk model DeepLabV3+ MobileViT-XXS + CBAM. Masukan berupa citra
Landsat-8, keluaran berupa peta area terbakar, peta probabilitas, dan estimasi luas area
terbakar dalam hektar dan km².

## Instalasi

```bash
pip install -r webapp/requirements.txt
```

## Menjalankan

Dari folder akar repositori, dengan *checkpoint* hasil validasi silang:

```bash
# satu model (fold 0)
python webapp/app.py --run-dir lightning_logs/crossval_abl_cbam_multiseed_seed47 --folds 0

# ensemble lima model fold
python webapp/app.py --run-dir lightning_logs/crossval_abl_cbam_multiseed_seed47 --folds 0 1 2 3 4

# checkpoint tertentu
python webapp/app.py --ckpt path/ke/model.ckpt
```

Buka `http://127.0.0.1:7860` di browser. Tambahkan `--share` untuk tautan publik sementara.

## Sumber citra

1. **Unggah GeoTIFF** dalam format dataset (Prabowo dkk., 2022): reflektansi
   *top-of-atmosphere* Level-1 dikali 65.535, urutan pita B1–B7 dan B9, nilai 0 = *nodata*,
   bergeoreferensi. Contoh: berkas pada `data/indonesia/images/`.
2. **Microsoft Planetary Computer** (`landsat-c2-l2`): isi kotak koordinat dan rentang
   tanggal, cari *scene*, lalu ambil. Citra dipotong dan diproyeksikan ke grid data latih
   (EPSG:4326, 0,00025°). Piksel awan dari pita QA_PIXEL dapat dikeluarkan dari luas.

### Harmonisasi Planetary Computer

Planetary Computer hanya menyediakan Landsat 8/9 sebagai Level-2 (*surface reflectance*),
sedangkan model dilatih pada Level-1 ToA. `kalibrasi_planetary.py` mencocokkan *tile*
dataset dengan citra Planetary Computer pada lokasi dan tanggal yang sama, lalu
menyimpan pemetaan linear per pita ke `harmonisasi_planetary.json` yang dipakai otomatis
oleh aplikasi:

```bash
python webapp/kalibrasi_planetary.py                       # hanya fitting
python webapp/kalibrasi_planetary.py --run-dir lightning_logs/crossval_abl_cbam_multiseed_seed47
                                                           # + IoU model: dataset vs L2 mentah vs L2 harmonisasi
```

## Perhitungan luas

Luas = jumlah luas piksel yang diprediksi terbakar. Untuk CRS geografis (EPSG:4326) luas
setiap baris piksel dihitung secara geodesik pada elipsoid WGS84 (sekitar 27,7 m × 27,7 m
per piksel di Indonesia); untuk CRS terproyeksi (misalnya UTM) luas piksel = |a·e| dari
transformasi raster. Persentase dihitung terhadap luas piksel yang valid (bukan *nodata*).

Estimasi luas mewarisi kesalahan model (IoU rata-rata sekitar 0,70 pada data uji), tidak
membedakan bekas terbakar lama dan baru, dan citra Planetary Computer melewati
harmonisasi radiometrik sehingga akurasinya dapat lebih rendah daripada pada data latih.
