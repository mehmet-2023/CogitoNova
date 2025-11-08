"""
CogitoNova - Veritabanı İşlemleri
"""

import sqlite3
import threading
from datetime import datetime, timezone
from config import TRAINER_DB, SESSION_DB


def init_databases():
    """Veritabanlarını başlat"""
    # Trainer veritabanı
    conn = sqlite3.connect(TRAINER_DB)
    cur = conn.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS examples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        speaker TEXT,
        message TEXT,
        context TEXT,
        ts TEXT
    )""")
    cur.execute("""CREATE TABLE IF NOT EXISTS intervention_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        turn INTEGER,
        trigger TEXT,
        action TEXT,
        ts TEXT
    )""")
    conn.commit()
    conn.close()

    # Session veritabanı
    conn = sqlite3.connect(SESSION_DB, check_same_thread=False)
    cur = conn.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS sessions (
        sid TEXT PRIMARY KEY,
        created_at TEXT,
        last_agent TEXT,
        turn INTEGER
    )""")
    cur.execute("""CREATE TABLE IF NOT EXISTS dialogs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        sid TEXT,
        speaker TEXT,
        message TEXT,
        inner TEXT,
        confidence REAL,
        mem_flag INTEGER,
        desire REAL,
        ts TEXT
    )""")
    conn.commit()
    conn.close()


def load_training_examples(limit=10):
    """En iyi örnekleri yükle"""
    conn = sqlite3.connect(TRAINER_DB)
    cur = conn.cursor()
    cur.execute("SELECT speaker, message, context FROM examples ORDER BY id DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    conn.close()
    return [(s, m, c) for s, m, c in rows]


def save_example(speaker, message, context):
    """İyi örnek kaydet - kalite kontrollü"""
    from config import BANNED_WORDS
    
    # Kalite kontrolü
    msg_lower = message.lower()
    word_count = len(message.split())
    
    # Çok uzun veya çok kısa
    if word_count < 5 or word_count > 25:
        return
    
    # Yasaklı kelimeler var mı?
    if any(word in msg_lower for word in BANNED_WORDS):
        return
    
    # Kaydet
    conn = sqlite3.connect(TRAINER_DB)
    cur = conn.cursor()
    cur.execute("INSERT INTO examples (speaker, message, context, ts) VALUES (?,?,?,?)",
                (speaker, message, context, datetime.now(timezone.utc).isoformat()))
    conn.commit()
    conn.close()


def save_dialog(sid, speaker, msg, inner="ok", conf=0.8, mem=True, desire=0.1):
    """Dialog kaydet - async"""
    def job():
        conn = sqlite3.connect(SESSION_DB, check_same_thread=False)
        cur = conn.cursor()
        cur.execute("""INSERT INTO dialogs (sid,speaker,message,inner,confidence,mem_flag,desire,ts)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    (sid, speaker, msg, inner, conf, int(mem), desire, 
                     datetime.now(timezone.utc).isoformat()))
        conn.commit()
        conn.close()
    threading.Thread(target=job, daemon=True).start()


def get_session(sid):
    """Session bilgisini al"""
    conn = sqlite3.connect(SESSION_DB, check_same_thread=False)
    cur = conn.cursor()
    cur.execute("SELECT last_agent, turn FROM sessions WHERE sid=?", (sid,))
    row = cur.fetchone()
    conn.close()
    return row


def create_session(sid):
    """Yeni session oluştur"""
    conn = sqlite3.connect(SESSION_DB, check_same_thread=False)
    cur = conn.cursor()
    cur.execute("INSERT INTO sessions (sid, created_at, last_agent, turn) VALUES (?,?,?,?)",
                (sid, datetime.now(timezone.utc).isoformat(), None, 0))
    conn.commit()
    conn.close()


def update_session(sid, last_agent, turn):
    """Session güncelle"""
    conn = sqlite3.connect(SESSION_DB, check_same_thread=False)
    cur = conn.cursor()
    cur.execute("UPDATE sessions SET last_agent=?, turn=? WHERE sid=?", 
                (last_agent, turn, sid))
    conn.commit()
    conn.close()


def get_recent_dialogs(sid, limit=30):
    """Son dialogları al"""
    conn = sqlite3.connect(SESSION_DB, check_same_thread=False)
    cur = conn.cursor()
    cur.execute("SELECT speaker, message FROM dialogs WHERE sid=? ORDER BY id DESC LIMIT ?", 
                (sid, limit))
    rows = cur.fetchall()
    conn.close()
    return rows[::-1]  # Ters çevir (eski -> yeni)


def get_intervention_count():
    """Toplam müdahale sayısı"""
    conn = sqlite3.connect(TRAINER_DB)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM intervention_log")
    count = cur.fetchone()[0]
    conn.close()
    return count
