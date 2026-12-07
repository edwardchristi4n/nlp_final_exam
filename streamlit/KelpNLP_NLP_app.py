"""
KelpNLP - Aplikasi Streamlit UAS Pemrosesan Bahasa Alami 2026/2027

Menu:
  1. Prediksi Multilabel  -> jenis serangan verbal (IndoBERTweet fine-tuning)
  2. Prediksi NER         -> pihak yang disebut (IndoBERT-p1 token classification)
  3. Integrated Analysis  -> kedua model pada teks yang sama + ringkasan konsistensi

Jalankan dari folder proyek:
  streamlit run streamlit/KelpNLP_NLP_app.py

Model dibaca dari folder models/. Kalau belum ada, model diunduh dari Hugging Face Hub
(dikunci ke commit tertentu dan dicek SHA256-nya), sama seperti di notebook.
Fungsi prediksi disalin dari notebook supaya hasil aplikasi = hasil evaluasi.
"""
import hashlib
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

st.set_page_config(page_title="KelpNLP - Analisis Serangan Verbal", page_icon="🛡️", layout="wide")

# ---------- lokasi file ----------
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "dataset"
PENDUKUNG_DIR = ROOT / "file_pendukung"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model terbaik di Hugging Face Hub (sama dengan notebook)
HF_MODELS = {
    "multilabel": {"repo": "gallienKrugger/KelpNLP-multilabel-indobertweet",
                   "revision": "9720b3e4399ee185ee293b43c53075c67e9efa07",
                   "sha256": "b4cacd12d9ff6ea706587e34f1adaffc26213547dc474ea832d5a29703eb6969",
                   "dir": MODEL_DIR / "KelpNLP_best_multilabel_model"},
    "ner": {"repo": "gallienKrugger/KelpNLP-ner-indobert",
            "revision": "875eada1906d81c5766dd65d94232eb1aed0502e",
            "sha256": "00934ca9807ecc4ff27c9f41ac14c77505a0bca2b3a18807cfa0b5ee31014511",
            "dir": MODEL_DIR / "KelpNLP_best_NER_model"},
}

# ---------- arti label (ringkas, mengikuti guideline anotasi) ----------
ARTI_LABEL = {
    "INSULTING": "menghina atau merendahkan pihak lain",
    "MOCKING": "mengejek atau menyindir (sering secara tersirat/sarkas)",
    "ACCUSING": "menuduh pihak lain berbuat buruk atau punya niat buruk",
    "PROVOKING": "menghasut atau mengajak orang lain bertindak (misal 'bubarkan')",
    "CURSING": "mengumpat atau menyumpahi",
}
ARTI_ENTITAS = {
    "GOV_ORG": "lembaga pemerintah/negara (termasuk BUMN)",
    "NONGOV_ORG": "organisasi non-pemerintah (perusahaan, klub, LSM)",
    "PERSON": "nama orang",
    "GROUP": "kelompok orang tanpa nama organisasi",
}
WARNA_ENTITAS = {"GOV_ORG": "#BFDBFE", "NONGOV_ORG": "#BBF7D0", "PERSON": "#FED7AA", "GROUP": "#E9D5FF"}

CONTOH = [
    "Bubarkan saja KPAI, lembaga tidak berguna!",
    "Selamat ya KPAI, berhasil bikin atlet muda kehilangan kesempatan",
    "Bubarkan KPAI! Pak Jokowi harus tegas sama komisioner yang cari panggung",
    "PB Djarum sudah lama membina atlet muda, beda dengan LSM yang cuma bisa protes",
    "Semoga audisi bulutangkis tahun depan tetap berjalan",
]


# =====================================================================
# 1. Memuat model
# =====================================================================
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(chunk), b""):
            h.update(blok)
    return h.hexdigest()


def siapkan_model(nama):
    """Pakai model di models/; kalau belum ada, unduh dari HF Hub (commit dikunci). Model lokal tidak ditimpa."""
    m = HF_MODELS[nama]
    folder, sumber = m["dir"], "folder models/"
    if not (folder / "kelpnlp_config.json").exists():
        from huggingface_hub import snapshot_download
        try:
            folder = Path(snapshot_download(m["repo"], revision=m["revision"], local_dir=folder,
                                            allow_patterns=["*.json", "*.safetensors"]))
        except OSError:      # folder proyek tidak bisa ditulisi -> pakai cache Hugging Face
            folder = Path(snapshot_download(m["repo"], revision=m["revision"],
                                            allow_patterns=["*.json", "*.safetensors"]))
        sumber = "unduhan Hugging Face Hub"
    berkas = folder / "model.safetensors"
    cocok = berkas.exists() and sha256_file(berkas) == m["sha256"]
    return folder, {"sumber": sumber, "repo": m["repo"], "commit": m["revision"][:7], "sha_cocok": cocok}


@st.cache_resource(show_spinner="Memuat model multilabel (hanya sekali)...")
def load_multilabel():
    folder, info = siapkan_model("multilabel")
    cfg = json.loads((folder / "kelpnlp_config.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder).to(DEVICE).eval()
    return {"cfg": cfg, "tok": tok, "model": model, "info": info}


@st.cache_resource(show_spinner="Memuat model NER (hanya sekali)...")
def load_ner():
    folder, info = siapkan_model("ner")
    cfg = json.loads((folder / "kelpnlp_config.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForTokenClassification.from_pretrained(folder).to(DEVICE).eval()
    return {"cfg": cfg, "tok": tok, "model": model, "info": info}


# =====================================================================
# 2. Prediksi multilabel (sama dengan predict_multilabel di notebook)
# =====================================================================
def predict_multilabel(bundle, texts, batch_size=32):
    cfg, out = bundle["cfg"], []
    for i in range(0, len(texts), batch_size):
        enc = bundle["tok"](list(texts[i:i + batch_size]), truncation=True, max_length=cfg["max_length"],
                            padding=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out.append(torch.sigmoid(bundle["model"](**enc).logits.float()).cpu().numpy())
    skor = np.vstack(out)
    pred = (skor >= np.array(cfg["thresholds"])).astype(int)
    return skor, pred


def fmt_labels(row, labels):
    return "|".join(l for l, v in zip(labels, row) if v) or "NONE"


# =====================================================================
# 3. Prediksi NER (sama dengan predict_entities di notebook)
# =====================================================================
def repair_bio(tags):
    """I- yang tidak didahului B-/I- tipe sama diubah jadi B- (supaya span selalu valid)."""
    out = []
    for i, t in enumerate(tags):
        if t.startswith("I-") and (i == 0 or out[-1][2:] != t[2:]):
            t = "B-" + t[2:]
        out.append(t)
    return out


def bio_to_spans(text, tokens, tags):
    spans, cur = [], None
    for (w, a, b), t in zip(tokens, repair_bio(tags)):
        if t.startswith("B-"):
            if cur: spans.append(cur)
            cur = {"start": a, "end": b, "label": t[2:]}
        elif t.startswith("I-"):
            cur["end"] = b
        else:
            if cur: spans.append(cur)
            cur = None
    if cur: spans.append(cur)
    return [{**s, "text": text[s["start"]:s["end"]]} for s in spans]


def chunk_words(tok, ws, max_sub):
    """Teks yang lebih dari max_sub subword dipecah per kata (sama seperti saat training)."""
    ids = tok(ws, is_split_into_words=True, add_special_tokens=False).word_ids()
    counts = [0] * len(ws)
    for w in ids:
        if w is not None:
            counts[w] += 1
    chunks, start, total = [], 0, 0
    for i, c in enumerate(counts):
        if total + c > max_sub and i > start:
            chunks.append((start, i)); start, total = i, 0
        total += c
    return chunks + [(start, len(ws))]


def bert_predict_tags(ws, tok, model, max_len):
    """Tag tiap kata = argmax pada subword pertama. Confidence = probabilitas tag itu (tidak mengubah tag)."""
    tags, conf = ["O"] * len(ws), [1.0] * len(ws)
    for a, b in chunk_words(tok, ws, max_len - 2):
        enc = tok(ws[a:b], is_split_into_words=True, truncation=True, max_length=max_len, return_tensors="pt")
        wid = enc.word_ids()
        with torch.no_grad():
            prob = torch.softmax(model(**{k: v.to(DEVICE) for k, v in enc.items()}).logits[0].float(), -1).cpu()
        pred = prob.argmax(-1).tolist()
        prev = None
        for pos, w in enumerate(wid):
            if w is not None and w != prev:
                tags[a + w] = model.config.id2label[pred[pos]]
                conf[a + w] = float(prob[pos, pred[pos]])
            prev = w
    return repair_bio(tags), conf


def predict_entities(bundle, text):
    cfg = bundle["cfg"]
    toks = [(m.group(), m.start(), m.end()) for m in re.finditer(cfg["token_pattern"], text)]
    if not toks:
        return []
    tags, conf = bert_predict_tags([w for w, _, _ in toks], bundle["tok"], bundle["model"], cfg["max_length"])
    spans = bio_to_spans(text, toks, tags)
    for s in spans:       # confidence entitas = rata-rata confidence kata-katanya
        idx = [i for i, (_, a, b) in enumerate(toks) if a >= s["start"] and b <= s["end"]]
        s["confidence"] = float(np.mean([conf[i] for i in idx]))
    return spans


# =====================================================================
# 4. Komponen tampilan
# =====================================================================
def chip(teks, warna="#FECACA", tulisan="#7F1D1D"):
    return (f"<span style='background:{warna};color:{tulisan};padding:4px 12px;border-radius:14px;"
            f"font-weight:600;margin-right:6px;display:inline-block;margin-bottom:4px'>{html.escape(teks)}</span>")


def highlight_html(text, spans):
    parts, pos = [], 0
    for s in sorted(spans, key=lambda s: s["start"]):
        parts.append(html.escape(text[pos:s["start"]]))
        parts.append(f"<mark style='background:{WARNA_ENTITAS.get(s['label'], '#E5E7EB')};color:#111827;"
                     f"padding:2px 5px;border-radius:5px'>{html.escape(text[s['start']:s['end']])}"
                     f"<sup style='font-size:0.65em;font-weight:700;margin-left:3px'>{s['label']}</sup></mark>")
        pos = s["end"]
    parts.append(html.escape(text[pos:]))
    return ("<div style='line-height:2.1;font-size:1.05rem;padding:12px 14px;border:1px solid rgba(128,128,128,.35);"
            "border-radius:8px;white-space:pre-wrap'>" + "".join(parts) + "</div>")


def legenda_entitas():
    st.markdown(" ".join(f"<span style='background:{w};color:#111827;padding:2px 8px;border-radius:5px;"
                         f"font-size:0.85rem'>{l}</span> <span style='font-size:0.85rem'>{ARTI_ENTITAS[l]}</span>&nbsp;&nbsp;"
                         for l, w in WARNA_ENTITAS.items()), unsafe_allow_html=True)


def input_teks(key, label="Tulis atau tempel teks komentar"):
    """Pilih contoh atau tulis sendiri. Mengembalikan teks (sudah di-strip) saat tombol ditekan, selain itu None."""
    def isi_contoh():
        if st.session_state[f"{key}_contoh"] != "-":
            st.session_state[f"{key}_teks"] = st.session_state[f"{key}_contoh"]
    st.selectbox("Contoh teks (opsional)", ["-"] + CONTOH, key=f"{key}_contoh", on_change=isi_contoh)
    teks = st.text_area(label, key=f"{key}_teks", height=110, max_chars=5000,
                        placeholder="Contoh: Bubarkan saja KPAI, lembaga tidak berguna!")
    if st.button("Analisis", type="primary", key=f"{key}_btn"):
        if not teks.strip():
            st.warning("Teks masih kosong. Tulis teks atau pilih contoh dulu.")
            return None
        st.session_state[f"{key}_hasil"] = teks.strip()
    return st.session_state.get(f"{key}_hasil")


# =====================================================================
# 5. Tampilan hasil multilabel & NER (dipakai juga di Integrated Analysis)
# =====================================================================
def tampil_multilabel(bundle, teks, ringkas=False):
    cfg = bundle["cfg"]
    labels, thr = cfg["labels"], cfg["thresholds"]
    skor, pred = predict_multilabel(bundle, [teks])
    skor, pred = skor[0], pred[0]
    aktif = [l for l, v in zip(labels, pred) if v]

    st.markdown("**Label terprediksi:**")
    if aktif:
        st.markdown("".join(chip(l) for l in aktif), unsafe_allow_html=True)
    else:
        st.markdown(chip("NONE (tidak ada serangan)", "#E5E7EB", "#374151"), unsafe_allow_html=True)

    urut = list(range(len(labels)))[::-1]
    fig = go.Figure(go.Bar(x=[skor[i] for i in urut], y=[labels[i] for i in urut], orientation="h",
                           marker_color=["#DC2626" if pred[i] else "#9CA3AF" for i in urut],
                           text=[f"{skor[i]:.2f}" for i in urut], textposition="outside"))
    fig.add_vline(x=thr[0], line_dash="dash", line_color="#2563EB",
                  annotation_text=f"threshold {thr[0]:.1f}", annotation_position="top")
    fig.update_layout(height=230 if ringkas else 260, margin=dict(l=10, r=30, t=30, b=10),
                      xaxis=dict(range=[0, 1.08], title="probabilitas"), showlegend=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    if not ringkas:
        st.dataframe(pd.DataFrame({
            "Label": labels, "Arti": [ARTI_LABEL.get(l, "") for l in labels],
            "Probabilitas": np.round(skor, 3), "Threshold": thr,
            "Hasil": ["✅ aktif" if v else "-" for v in pred]}), hide_index=True, width="stretch")

        # ---------- interpretasi ----------
        kalimat = []
        if aktif:
            isi = ", ".join(f"**{l}** ({skor[labels.index(l)]:.2f}: {ARTI_LABEL.get(l, '')})" for l in aktif)
            kalimat.append(f"Model menilai teks ini mengandung {len(aktif)} jenis serangan: {isi}.")
        else:
            j = int(np.argmax(skor))
            kalimat.append(f"Tidak ada label dengan probabilitas ≥ {thr[0]:.1f}, jadi teks dianggap **NONE** (tidak menyerang). "
                           f"Skor tertinggi hanya {labels[j]} ({skor[j]:.2f}).")
        ragu = [l for l, s, t in zip(labels, skor, thr) if abs(s - t) < 0.1]
        if ragu:
            kalimat.append(f"Skor {', '.join(ragu)} dekat dengan threshold, jadi keputusan untuk label itu kurang yakin.")
        if "CURSING" in labels:
            kalimat.append("Catatan: CURSING sangat jarang di data latih (7 teks), sehingga model hampir tidak pernah memprediksinya.")
        n_tok = len(bundle["tok"](teks)["input_ids"])
        if n_tok > cfg["max_length"]:
            kalimat.append(f"Teks ini {n_tok} token; model hanya membaca {cfg['max_length']} token pertama (sama seperti saat training).")
        st.info("**Interpretasi:** " + " ".join(kalimat))
    return aktif


def tampil_ner(bundle, teks, ringkas=False):
    spans = predict_entities(bundle, teks)
    st.markdown(highlight_html(teks, spans), unsafe_allow_html=True)
    if not ringkas:
        legenda_entitas()
    if not spans:
        st.info("**Interpretasi:** Tidak ada entitas (lembaga, organisasi, orang, atau kelompok) yang terdeteksi pada teks ini.")
        return spans

    tabel = pd.DataFrame({
        "Entitas": [s["text"] for s in spans], "Label": [s["label"] for s in spans],
        "Start": [s["start"] for s in spans], "End": [s["end"] for s in spans],
        "Confidence": [round(s["confidence"], 3) for s in spans],
        "Offset cocok": ["✅" if teks[s["start"]:s["end"]] == s["text"] else "❌" for s in spans]})
    st.dataframe(tabel, hide_index=True, width="stretch")

    if not ringkas:
        per_label = {}
        for s in spans:
            per_label.setdefault(s["label"], []).append(s["text"])
        isi = "; ".join(f"{len(v)} {l} ({', '.join(dict.fromkeys(v))})" for l, v in per_label.items())
        kalimat = [f"Ditemukan {len(spans)} entitas: {isi}."]
        rendah = [s["text"] for s in spans if s["confidence"] < 0.7]
        if rendah:
            kalimat.append(f"Confidence rendah untuk {', '.join(rendah)}, jadi label entitas ini perlu dicek ulang.")
        kalimat.append("Posisi start-end menunjuk langsung ke karakter pada teks asli.")
        st.info("**Interpretasi:** " + " ".join(kalimat))
    return spans


# =====================================================================
# 6. Data test (untuk contoh Integrated Analysis dan uji konsistensi)
# =====================================================================
@st.cache_data
def load_test():
    f_ml, f_ner = DATA_DIR / "KelpNLP_multilabel_test.csv", DATA_DIR / "KelpNLP_ner_test.jsonl"
    if not (f_ml.exists() and f_ner.exists()):
        return None
    ml = pd.read_csv(f_ml)[["id", "text", "labels"]]
    ner = pd.DataFrame([json.loads(l) for l in f_ner.read_text(encoding="utf-8").splitlines() if l.strip()])
    return ml.merge(ner[["id", "spans"]], on="id")


def kategori(serangan, ada_pihak, pihak_gold=None):
    """Aturan yang sama dengan analisis hubungan kedua model (bagian 6.4) di notebook NER."""
    if not serangan or ada_pihak:
        return "Konsisten"
    if pihak_gold is None:
        return "Sebagian konsisten"
    return "Kontradiktif" if pihak_gold else "Sebagian konsisten"


def uji_konsistensi(ml, ner):
    """Bandingkan prediksi aplikasi dengan file prediksi test yang disimpan notebook."""
    f_ml = PENDUKUNG_DIR / "multilabel" / "KelpNLP_multilabel_test_predictions.csv"
    f_ner = PENDUKUNG_DIR / "ner" / "KelpNLP_NER_test_predictions_IndoBERT.jsonl"
    if not (f_ml.exists() and f_ner.exists()):
        st.warning("File prediksi notebook tidak ditemukan.")
        return
    labels = ml["cfg"]["labels"]
    df = pd.read_csv(f_ml)
    skor, pred = predict_multilabel(ml, df["text"].tolist())
    sama_ml = sum(fmt_labels(p, labels) == g for p, g in zip(pred, df["pred"]))
    selisih = float(np.abs(skor - df[[f"skor_{l}" for l in labels]].to_numpy()).max())
    rows = [json.loads(l) for l in f_ner.read_text(encoding="utf-8").splitlines() if l.strip()]
    key = lambda spans: sorted((s["start"], s["end"], s["label"]) for s in spans)
    prog = st.progress(0.0, text="Menjalankan NER pada data test...")
    sama_ner = 0
    for i, r in enumerate(rows):
        sama_ner += key(predict_entities(ner, r["text"])) == key(r["pred"])
        prog.progress((i + 1) / len(rows), text=f"NER {i + 1}/{len(rows)}")
    prog.empty()
    (st.success if sama_ml == len(df) else st.error)(
        f"Multilabel: {sama_ml}/{len(df)} prediksi sama (selisih skor maks {selisih:.4f})")
    (st.success if sama_ner == len(rows) else st.error)(f"NER: {sama_ner}/{len(rows)} prediksi entitas sama")


# =====================================================================
# 7. Halaman
# =====================================================================
def halaman_multilabel(ml):
    st.header("Prediksi Multilabel")
    st.caption("Mendeteksi jenis serangan verbal dalam komentar. Satu teks bisa punya lebih dari satu label. "
               "Label aktif kalau probabilitasnya ≥ threshold; kalau tidak ada yang aktif, teks dianggap NONE.")
    teks = input_teks("ml")
    if teks:
        st.divider()
        tampil_multilabel(ml, teks)


def halaman_ner(ner):
    st.header("Prediksi NER")
    st.caption("Mengenali pihak yang disebut dalam komentar: lembaga pemerintah, organisasi non-pemerintah, orang, "
               "dan kelompok. Entitas di-highlight langsung pada teks.")
    teks = input_teks("ner")
    if teks:
        st.divider()
        tampil_ner(ner, teks)


def halaman_integrated(ml, ner):
    st.header("Integrated Analysis")
    st.caption("Kedua model dijalankan pada teks yang sama: **apa** jenis serangannya (multilabel) dan "
               "**siapa** pihak yang disebut (NER).")
    test = load_test()
    sumber = st.radio("Sumber teks", ["Tulis sendiri", "Ambil dari data test"], horizontal=True,
                      disabled=test is None)
    gold = None
    if sumber == "Ambil dari data test" and test is not None:
        pilih = st.selectbox("Pilih teks data test", test.index,
                             format_func=lambda i: f"{test.at[i, 'id']} - {test.at[i, 'text'][:90]}")
        r = test.loc[pilih]
        st.text_area("Teks", r["text"], height=110, disabled=True, key=f"int_test_teks_{pilih}")
        if st.button("Analisis", type="primary", key="int_btn_test"):
            st.session_state["int_test_hasil"] = pilih
        teks = r["text"] if st.session_state.get("int_test_hasil") == pilih else None
        gold = r
    else:
        teks = input_teks("int")
    if not teks:
        return

    st.divider()
    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Jenis serangan")
        aktif = tampil_multilabel(ml, teks, ringkas=True)
    with kanan:
        st.subheader("Pihak yang disebut")
        spans = tampil_ner(ner, teks, ringkas=True)
    legenda_entitas()

    # ---------- ringkasan konsistensi ----------
    pihak = ", ".join(f"{s['text']} ({s['label']})" for s in spans)
    jenis = ", ".join(aktif)
    kat = kategori(bool(aktif), bool(spans), None if gold is None else len(gold["spans"]) > 0)
    if aktif and spans:
        alasan = f"Teks berisi serangan **{jenis}** dan pihak yang disebut terdeteksi: {pihak}. Pihak ini kemungkinan menjadi sasaran serangan."
    elif aktif:
        alasan = f"Teks berisi serangan **{jenis}**, tetapi tidak ada pihak yang terdeteksi sebagai entitas."
        alasan += (" Menurut data gold teks ini sebenarnya menyebut pihak tertentu, jadi NER melewatkan sasarannya."
                   if kat == "Kontradiktif" else " Sasarannya mungkin tersirat (misal 'mereka', 'lembaga ini').")
    elif spans:
        alasan = f"Tidak ada serangan. Pihak yang disebut ({pihak}) hanya muncul sebagai rujukan, bukan sasaran serangan."
    else:
        alasan = "Tidak ada serangan dan tidak ada pihak yang disebut."
    tampil = {"Konsisten": st.success, "Sebagian konsisten": st.warning, "Kontradiktif": st.error}[kat]
    tampil(f"**Ringkasan konsistensi: {kat}.** {alasan}")
    st.caption("Aturan: Konsisten = tidak ada serangan, atau ada serangan dan pihaknya terdeteksi. "
               "Sebagian konsisten = ada serangan tapi pihaknya tidak terdeteksi. "
               "Kontradiktif (khusus data test) = seperti sebelumnya, padahal data gold menyebut pihak tertentu. "
               "Aturan ini sama dengan analisis hubungan kedua model di notebook.")

    if gold is not None:
        with st.expander("Bandingkan dengan label gold (anotasi)", expanded=True):
            pred_ml = jenis or "NONE"
            pred_ner = {(s["start"], s["end"], s["label"]) for s in spans}
            gold_ner = {(s["start"], s["end"], s["label"]) for s in gold["spans"]}
            c1, c2 = st.columns(2)
            c1.markdown(f"**Multilabel gold:** {gold['labels']}  \n**Prediksi:** {pred_ml}  \n"
                        f"{'✅ sama persis' if pred_ml == gold['labels'] else '❌ berbeda'}")
            daftar_gold = ", ".join(f"{s['text']} ({s['label']})" for s in gold["spans"]) or "-"
            c2.markdown(f"**Entitas gold:** {daftar_gold}  \n"
                        f"{'✅ semua entitas sama' if pred_ner == gold_ner else '❌ ada entitas yang berbeda'}")


# =====================================================================
# 8. Sidebar + main
# =====================================================================
def info_model(judul, bundle, metrik):
    cfg, info = bundle["cfg"], bundle["info"]
    st.markdown(f"**{judul}:** {cfg.get('nama', 'IndoBERT fine-tuning')} {'✅' if info['sha_cocok'] else '⚠️'}")
    st.caption(metrik)
    with st.expander("Detail model"):
        st.caption(f"Base: `{cfg['base_model']}`  \nSumber: {info['sumber']}  \n"
                   f"Hugging Face: `{info['repo']}` @ `{info['commit']}`  \n"
                   f"SHA256 sama dengan model di laporan: {'ya ✅' if info['sha_cocok'] else 'tidak ⚠️'}")


def main():
    with st.sidebar:
        st.title("🛡️ KelpNLP")
        st.caption("Serangan verbal dan sasarannya pada komentar berita polemik KPAI vs PB Djarum")
        menu = st.radio("Menu", ["Prediksi Multilabel", "Prediksi NER", "Integrated Analysis"])

    try:
        ml, ner = load_multilabel(), load_ner()
    except Exception as e:  # noqa: BLE001
        st.error(f"Model gagal dimuat: {e}\n\nPastikan folder models/ berisi model, atau komputer terhubung ke internet "
                 "supaya model bisa diunduh dari Hugging Face Hub (lihat models/KelpNLP_link_model.txt).")
        st.stop()

    with st.sidebar:
        st.divider()
        st.subheader("Model yang dipakai")
        t = ml["cfg"].get("test", {})
        info_model("Multilabel", ml, f"Test: macro-F1 {t.get('macro_F1_4', 0):.3f} · micro-F1 {t.get('micro_F1', 0):.3f}")
        t = ner["cfg"].get("test", {})
        info_model("NER", ner, f"Test: micro-F1 {t.get('micro_F1', 0):.3f} · macro-F1 {t.get('macro_F1', 0):.3f}")
        st.caption(f"Teks diproses apa adanya (tanpa normalisasi), sama seperti saat training. "
                   f"Prediksi 100% dari model hasil training, tanpa aturan manual. Device: {DEVICE.type.upper()}")
        with st.expander("Uji konsistensi dengan notebook"):
            st.caption("Menjalankan aplikasi pada 154 teks test lalu membandingkannya dengan prediksi yang disimpan notebook.")
            if st.button("Jalankan uji"):
                uji_konsistensi(ml, ner)

    {"Prediksi Multilabel": lambda: halaman_multilabel(ml),
     "Prediksi NER": lambda: halaman_ner(ner),
     "Integrated Analysis": lambda: halaman_integrated(ml, ner)}[menu]()


main()
