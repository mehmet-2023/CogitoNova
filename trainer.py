"""
CogitoNova - Aktif Trainer Sistemi
Döngüleri tespit eder ve müdahale eder
"""

import re
import random
from datetime import datetime, timezone
import sqlite3
from config import (BANNED_WORDS, BORING_PATTERNS, CONVERSATION_STARTERS, 
                   TRAINER_CONFIG, TRAINER_DB)


class ActiveTrainer:
    """
    Gelişmiş trainer sistemi:
    - Döngü tespiti
    - Benzerlik kontrolü
    - Otomatik müdahale
    - Yeni konu başlatma
    """
    
    def __init__(self):
        self.recent_messages = []
        self.message_hashes = []
        self.last_intervention = 0
        self.forced_starters = 0
        self.config = TRAINER_CONFIG
    
    def log_intervention(self, turn, trigger, action):
        """Müdahaleyi logla"""
        conn = sqlite3.connect(TRAINER_DB)
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO intervention_log (turn, trigger, action, ts) VALUES (?,?,?,?)",
            (turn, trigger, action, datetime.now(timezone.utc).isoformat())
        )
        conn.commit()
        conn.close()
    
    def get_message_fingerprint(self, msg):
        """
        Mesajın benzersiz parmak izini oluştur
        Benzer mesajları tespit için kullanılır
        """
        # Küçük harfe çevir, noktalama kaldır
        clean = re.sub(r'[^\w\s]', '', msg.lower())
        words = clean.split()
        
        # Anlamlı kelimeleri al (3 harften uzun)
        meaningful = sorted([w for w in words if len(w) > 2])
        
        # İlk 5 anlamlı kelimeyi birleştir
        return ' '.join(meaningful[:5]) if meaningful else ''
    
    def is_similar_to_recent(self, msg):
        """Mesaj son mesajlara çok benzer mi?"""
        if len(self.message_hashes) < 3:
            return False
        
        fingerprint = self.get_message_fingerprint(msg)
        if not fingerprint:
            return True  # Boş = anlamlı kelime yok = kötü
        
        # Son 10 mesajla karşılaştır
        for old_fp in self.message_hashes[-10:]:
            if fingerprint == old_fp:
                return True
        
        return False
    
    def detect_short_messages(self, messages):
        """Çok kısa mesajları tespit et"""
        if len(messages) < 3:
            return False
        
        last_msgs = messages[-5:]
        short_count = sum(1 for _, m in last_msgs if len(m.split()) <= 3)
        return short_count >= 3
    
    def detect_banned_words(self, messages):
        """Yasaklı kelime kullanımını tespit et"""
        if len(messages) < 3:
            return False
        
        last_msgs = [m.lower() for _, m in messages[-5:]]
        banned_count = sum(
            1 for m in last_msgs 
            if any(word in m for word in BANNED_WORDS)
        )
        return banned_count >= 3
    
    def detect_boring_patterns(self, messages):
        """Sıkıcı pattern'leri tespit et"""
        if len(messages) < 3:
            return False
        
        last_msgs = [m.lower() for _, m in messages[-5:]]
        pattern_count = sum(
            1 for m in last_msgs 
            if any(re.search(p, m) for p in BORING_PATTERNS)
        )
        return pattern_count >= 2
    
    def detect_repetition(self, messages):
        """Tekrar eden mesajları tespit et"""
        if len(messages) < 4:
            return False
        
        last_msgs = [m.lower().strip() for _, m in messages[-6:]]
        unique_count = len(set(last_msgs))
        total_count = len(last_msgs)
        
        # %60'dan azı benzersiz ise tekrar var demektir
        return unique_count < total_count * 0.6
    
    def detect_keyword_repetition(self, messages):
        """Aynı anahtar kelimelerin tekrarını tespit et"""
        if len(messages) < 4:
            return False
        
        # Son 5 mesajdaki kelimeleri topla
        last_msgs = [m.lower().split() for _, m in messages[-5:]]
        all_words = []
        for words in last_msgs:
            # Stopwords dışındaki kelimeleri al (3+ char)
            content_words = [w for w in words if len(w) >= 3 and w not in ['the', 'and', 'but', 'for', 'with', 'you', 'that', 'this', 'have', 'from', 'they', 'what', 'just', 'really', 'about']]
            all_words.extend(content_words)
        
        if not all_words:
            return False
        
        # En sık 3 kelime
        from collections import Counter
        common = Counter(all_words).most_common(3)
        if common:
            # İlk kelime 3+ kez tekrar ediyorsa döngü var
            if common[0][1] >= 3:
                return True
        
        return False
    
    def detect_nod_loop(self, messages):
        """
        Gelişmiş döngü tespiti
        Birden fazla kontrol yaparak döngüyü yakalar
        """
        if not messages or len(messages) < 3:
            return False
        
        # 1. Çok kısa mesajlar
        if self.detect_short_messages(messages):
            return True
        
        # 2. Yasaklı kelimeler
        if self.detect_banned_words(messages):
            return True
        
        # 3. Sıkıcı pattern'ler
        if self.detect_boring_patterns(messages):
            return True
        
        # 4. Tekrar eden mesajlar
        if self.detect_repetition(messages):
            return True
        
        # 5. Anahtar kelime tekrarı (örn: "pants" 3 kez)
        if self.detect_keyword_repetition(messages):
            return True
        
        return False
    
    def add_message(self, speaker, message):
        """Mesajı kaydet ve fingerprint oluştur"""
        self.recent_messages.append((speaker, message))
        
        # Son 20 mesajı tut
        if len(self.recent_messages) > 20:
            self.recent_messages = self.recent_messages[-20:]
        
        # Fingerprint kaydet
        fp = self.get_message_fingerprint(message)
        if fp:
            self.message_hashes.append(fp)
            if len(self.message_hashes) > 15:
                self.message_hashes = self.message_hashes[-15:]
    
    def intervene(self, turn, recent_messages):
        """
        Müdahale karar mekanizması
        Döngü tespit edilirse yeni konu başlatır
        """
        from config import get_random_topic
        
        # Çok sık müdahale etme
        if turn - self.last_intervention < self.config['min_intervention_gap']:
            return None
        
        # Döngü var mı?
        if self.detect_nod_loop(recent_messages):
            self.last_intervention = turn
            self.forced_starters += 1
            
            # %50 ihtimalle rastgele konu, %50 genel starter
            if random.random() < 0.5:
                topic_starter, _ = get_random_topic()
                intervention = topic_starter
            else:
                # Çeşitli müdahale stratejileri
                strategies = [
                    # Yeni konu başlat
                    lambda: random.choice(CONVERSATION_STARTERS),
                    # Direkt soru sor
                    lambda: "change the topic - what's something interesting you learned recently?",
                    lambda: "okay this is getting repetitive. someone share a hot take.",
                    lambda: "let's switch gears. anyone got a controversial opinion?",
                    # Uyarı ver
                    lambda: "this conversation is going in circles. say something new.",
                ]
                intervention = random.choice(strategies)()
            
            self.log_intervention(turn, "loop_detected", intervention)
            return intervention
        
        return None
    
    def should_force_new_topic(self, turn):
        """Yeni konu zorlanmalı mı?"""
        # Her 15 turda bir yeni konu
        if turn > 0 and turn % 15 == 0:
            return True
        
        # Son 3 mesaj çok benzer mi?
        if len(self.message_hashes) >= 3:
            recent_fps = self.message_hashes[-3:]
            if len(set(recent_fps)) <= 1:
                return True
        
        return False


# Global trainer instance
trainer = ActiveTrainer()
