# KelpNLP – Proyek UAS Pemrosesan Bahasa Alami 2026/2027

**Topik:** Jenis serangan verbal dan sasarannya pada komentar berita polemik KPAI vs PB Djarum.

Proyek ini melanjutkan gold dataset hasil anotasi UTS (999 komentar) menjadi dua model:

| Proyek | Tugas | Model terbaik | Hasil test |
|---|---|---|---|
| A | Multilabel text classification: `INSULTING`, `MOCKING`, `ACCUSING`, `PROVOKING`, `CURSING` (NONE = tidak ada label aktif) | IndoBERTweet fine-tuning | macro-F1 (4 label) 0,766 (CI 95% 0,719–0,806), micro-F1 0,731, Hamming loss 0,142, subset accuracy 0,468 |
| B | Named Entity Recognition: `GOV_ORG`, `NONGOV_ORG`, `PERSON`, `GROUP` (skema BIO/IOB2) | IndoBERT-p1 token classification | micro-F1 0,938, macro-F1 0,903 (seqeval strict) |

Kedua model juga dibandingkan pada teks yang sama (spesifikasi 6.4). Hasilnya: 129 konsisten, 24 sebagian konsisten, dan 1 kontradiktif dari 154 teks test.

**Anggota:** Edward Christian Imanuel Tambunan (240712822), Samuel Viva Gracia (240712828), Rhiquelshen Charolim (240712846)

## Link

- Aplikasi Streamlit: https://kelpnlp-app.streamlit.app/
- Model multilabel: https://huggingface.co/gallienKrugger/KelpNLP-multilabel-indobertweet
- Model NER: https://huggingface.co/gallienKrugger/KelpNLP-ner-indobert
- Cadangan model (Google Drive): https://drive.google.com/drive/folders/1pZ1Vm4TU3y2Uqh7nr77uJ0i12OEETa7D?usp=sharing
- Video demo: lihat `KelpNLP_anggota.txt`

## Struktur folder

```
dataset/
  gold/KelpNLP_dataset_annotation.jsonl   gold dataset UTS (999 teks, SHA256 dicek di notebook)
  KelpNLP_multilabel_{train,val,test}.csv split multilabel 690/155/154
  KelpNLP_ner_{train,val,test}.jsonl      split NER (ID sama dengan split multilabel)
notebook/
  KelpNLP_multilabel_modeling.ipynb       Proyek A
  KelpNLP_NER_modeling.ipynb              Proyek B + analisis hubungan kedua model
models/
  KelpNLP_link_model.txt                  link, commit, dan SHA256 model terbaik
  KelpNLP_best_multilabel_model/          (diunduh otomatis, tidak ikut Git/ZIP)
  KelpNLP_best_NER_model/                 (diunduh otomatis, tidak ikut Git/ZIP)
file_pendukung/
  multilabel/, ner/                       hasil tuning, history training, hasil dan prediksi test
streamlit/
  KelpNLP_NLP_app.py                      aplikasi (Prediksi Multilabel, Prediksi NER, Integrated Analysis)
  requirements.txt                        paket untuk deployment (torch CPU)
report/KelpNLP_laporan_UAS.pdf
code_pdf/KelpNLP_code_export_UAS.pdf
KelpNLP_anggota.txt
requirements.txt                          paket untuk menjalankan notebook (versi dikunci)
```

## Cara menjalankan

Diuji dengan Python 3.12.10 di Windows (GPU RTX 4050 6 GB).

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Apabila error pada instalasi venv jalankan: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass 

`requirements.txt` memakai torch versi CUDA 13.2. Untuk komputer tanpa GPU NVIDIA, pakai `pip install -r streamlit/requirements.txt` (torch CPU). Itu cukup untuk aplikasi dan evaluasi notebook, tetapi training ulang IndoBERT akan sangat lambat.

### Notebook

1. Jalankan `notebook/KelpNLP_multilabel_modeling.ipynb` dari atas sampai bawah. Notebook ini membuat file split yang juga dipakai notebook NER.
2. Jalankan `notebook/KelpNLP_NER_modeling.ipynb`.

Secara default `RUN_TUNING = False`: hasil tuning dibaca dari `file_pendukung/` dan model terbaik dipakai langsung, jadi IndoBERT tidak dilatih ulang. Kalau folder `models/` kosong, notebook mengunduh model dari Hugging Face Hub pada commit yang dikunci lalu mengecek SHA256-nya. Angka yang keluar sama dengan angka di laporan. Set `RUN_TUNING = True` untuk mengulang seluruh tuning dan training (butuh GPU).

### Aplikasi Streamlit

```bat
streamlit run streamlit/KelpNLP_NLP_app.py
```

Jalankan dari folder utama proyek. Aplikasi memakai model di `models/`, atau mengunduhnya dari Hugging Face Hub kalau belum ada. Di sidebar ada tombol **Uji konsistensi dengan notebook** yang menjalankan aplikasi pada 154 teks test dan membandingkannya dengan prediksi yang disimpan notebook.

## Reproducibility

- Gold dataset, file split, dan model dicek dengan SHA256.
- Seed tetap (split memakai seed 14, dipilih dari 20 kandidat karena paling seimbang dalam proporsi label, porsi entitas, dan ukuran split).
- Teks dipakai apa adanya dari gold (sudah dibersihkan di UTS), tanpa normalisasi tambahan, baik saat training maupun di aplikasi.
- Versi paket dikunci di `requirements.txt`.

## Sitasi

Model pretrained:
- Wilie, B., Vincentio, K., Winata, G. I., dkk. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding.* AACL-IJCNLP 2020. Model: `indobenchmark/indobert-base-p1`.
- Koto, F., Lau, J. H., & Baldwin, T. (2021). *IndoBERTweet: A Pretrained Language Model for Indonesian Twitter with Effective Domain-Specific Vocabulary Initialization.* EMNLP 2021. Model: `indolem/indobertweet-base-uncased`.

Library utama: Hugging Face Transformers (Wolf dkk., 2020), PyTorch, scikit-learn (Pedregosa dkk., 2011), iterative-stratification (Sechidis dkk., 2011), sklearn-crfsuite/CRFsuite (Okazaki, 2007), seqeval (Nakayama, 2018), dan Streamlit.

Dataset sumber yang dianotasi pada UTS: *Abusive Language Detection on Indonesian Online News Comments* (sitasi lengkap ada di laporan UTS).
