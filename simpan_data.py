"""Menyimpan isian pengguna ke database yang terpisah dari data training.

Modul ini tidak pernah membaca atau mengubah isi folder data/ dan model/.
Kalau secrets Supabase sudah diisi, data masuk ke Supabase. Kalau belum
(misalnya saat dicoba di laptop), data masuk ke file SQLite lokal.
"""

import json
import sqlite3
import urllib.request
from contextlib import closing
from datetime import datetime, timezone

import streamlit as st

TABEL = "isian_pengguna"
FILE_LOKAL = "isian_pengguna.db"


def _pengaturan_supabase():
    try:
        return st.secrets["SUPABASE_URL"].rstrip("/"), st.secrets["SUPABASE_KEY"]
    except (KeyError, FileNotFoundError):
        return None


def _kirim_supabase(url, key, baris):
    permintaan = urllib.request.Request(
        f"{url}/rest/v1/{TABEL}?on_conflict=id_sesi",
        data=json.dumps(baris).encode("utf-8"),
        headers={
            "apikey": key,
            "Content-Type": "application/json",
            # Satu sesi = satu baris: analisis ulang memperbarui baris yang sama.
            "Prefer": "resolution=merge-duplicates,return=minimal",
        },
        method="POST",
    )
    with urllib.request.urlopen(permintaan, timeout=8):
        pass


def _simpan_lokal(baris):
    kolom = list(baris)
    with closing(sqlite3.connect(FILE_LOKAL)) as koneksi, koneksi:
        koneksi.execute(
            f"CREATE TABLE IF NOT EXISTS {TABEL} "
            f"(id_sesi TEXT PRIMARY KEY, {', '.join(kolom[1:])})"
        )
        koneksi.execute(
            f"INSERT OR REPLACE INTO {TABEL} ({', '.join(kolom)}) "
            f"VALUES ({', '.join('?' for _ in kolom)})",
            list(baris.values()),
        )


def simpan_isian(id_sesi, jawaban_inti, jawaban_tambahan, skor, kategori):
    """Simpan satu isian. Mengembalikan "online", "lokal", atau None jika gagal."""
    baris = {
        "id_sesi": id_sesi,
        "waktu": datetime.now(timezone.utc).isoformat(),
        **{nama: int(nilai) for nama, nilai in jawaban_inti.items()},
        **{nama: int(nilai) for nama, nilai in jawaban_tambahan.items()},
        "skor": float(skor),
        "kategori": str(kategori),
    }
    try:
        supabase = _pengaturan_supabase()
        if supabase:
            _kirim_supabase(*supabase, baris)
            return "online"
        _simpan_lokal(baris)
        return "lokal"
    except Exception as error:  # Gagal menyimpan tidak boleh menghentikan aplikasi.
        print(f"Gagal menyimpan isian: {error}")
        return None
