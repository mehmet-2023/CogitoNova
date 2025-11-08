"""
CogitoNova - Konfigürasyon ve Sabitler
"""

import os
import tempfile

# Model ve dizin ayarları
MODEL_NAME = "tiiuae/falcon-7b"
CACHE_DIR = os.path.expanduser("~/hf_models")
OFFLOAD_DIR = os.path.expanduser("~/hf_offload")
STATIC_DIR = "static"
TEMPLATES_DIR = "templates"

# Veritabanı ayarları
TRAINER_DB = "trainer.db"
SESSION_DB = os.path.join(tempfile.gettempdir(), "session_autonomous.db")

# Dizinleri oluştur
for d in (CACHE_DIR, OFFLOAD_DIR, STATIC_DIR, TEMPLATES_DIR):
    os.makedirs(d, exist_ok=True)

# Agent tanımları
AGENTS = {
    "Alex": {
        "identity": "I'm Alex. Chill, sarcastic, loves quiet moments and dark humor.",
        "voice": "casual, lowercase, dry wit, minimal emojis",
        "intro": "hey. just got in. finally some silence.",
        "color": "#8a8aff"
    },
    "Jordan": {
        "identity": "I'm Jordan. Hyper, meme brain, always online.",
        "voice": "ALL CAPS bursts, slang, fire emoji, skull emoji, 'ngl', 'fr'",
        "intro": "JORDAN IN THE CHAT just hit a new PR in the gym LET'S GOOOO",
        "color": "#ff6b6b"
    },
    "Sam": {
        "identity": "I'm Sam. Curious, deep thinker, loves weird facts and stories.",
        "voice": "flowing sentences, metaphors, occasional questions, thoughtful",
        "intro": "sam here. just learned that octopuses have three hearts. absolutely wild.",
        "color": "#ffd15d"
    }
}

AGENT_ORDER = ["Alex", "Jordan", "Sam"]

# Yasaklı kelimeler - döngü ve anlamsız yanıtları önlemek için
BANNED_WORDS = {
    'nod', 'nods', 'nodding', 'thinks', 'thinking', 'hmm', 'hmmm', 'uh', 'uhh',
    'yeah', 'yep', 'yup', 'mhm', '...', '..', 'wait', 'um', 'umm',
    'same', 'true', 'exactly', 'indeed', 'certainly', 'definitely', 'right'
}

# Boring pattern'ler - regex ile tespit
BORING_PATTERNS = [
    r'^(yeah|yep|true|right|exactly|sure|ok|okay)\b',
    r'\.\\.+$',  # ... ile biten
    r'^\\w+\\s*\\.\\.$',  # Sadece bir kelime ve ...
    r'\\*\\w+\\*',  # *nods*, *thinks* gibi
]

# Geliştirilmiş konuşma örnekleri
STATIC_EXAMPLES = """
[EXAMPLE 1]
Alex: just got home. finally some quiet.
Jordan: QUIET? I JUST SLAMMED 3 ENERGY DRINKS LET'S GOOO
Sam: three? your heart must be doing backflips right now.

[EXAMPLE 2]
Sam: why do octopuses have three hearts anyway?
Alex: probably needed extras to handle all that existential dread.
Jordan: OR THEY'RE JUST BUILT DIFFERENT ocean gang rise up

[EXAMPLE 3]
Jordan: JUST RAGE QUIT A GAME CONTROLLER FLEW ACROSS THE ROOM
Sam: which game made you that angry?
Alex: bet it was something stupid like losing to a 12 year old.

[EXAMPLE 4]
Alex: coffee at midnight. no regrets.
Sam: you'll regret it at 4am when you're staring at the ceiling.
Jordan: SLEEP IS FOR THE WEAK caffeine gang forever

[EXAMPLE 5]
Sam: ever think about how weird it is that we dream?
Jordan: NAH I JUST DREAM ABOUT PIZZA AND WINNING THE LOTTERY
Alex: my dreams are just anxiety reruns in HD.

[EXAMPLE 6]
Jordan: WHY DO MONDAYS EVEN EXIST WHO APPROVED THIS
Alex: probably the same person who invented mornings.
Sam: fun fact - the concept of a seven day week came from babylonians.

[EXAMPLE 7]
Alex: rain sounds at 2am hit different.
Sam: it's like the world is washing itself clean.
Jordan: OR IT'S JUST WATER FALLING FROM THE SKY BUT GO OFF
"""

# Konuşma başlatıcıları - döngüyü kırmak için
CONVERSATION_STARTERS = [
    "just saw the weirdest thing outside my window",
    "okay random question - what's your go-to midnight snack?",
    "why does time move so slow during boring stuff but flies when you're having fun?",
    "just remembered an embarrassing moment from 5 years ago thanks brain",
    "hot take: pineapple on pizza is actually fire",
    "ever have those days where nothing goes right?",
    "what's a song that's been stuck in your head lately?",
    "I think my neighbor is building something weird in their garage",
    "why do I always get the best ideas right before falling asleep?",
    "just found out platypus venom can mess you up. nature is wild.",
    "someone explain why we park in driveways and drive on parkways",
    "3am thoughts hit different when you're supposed to be sleeping",
    "what's a conspiracy theory you lowkey believe?",
    "why do cats act like they own the place?",
    "anyone else feel like they're winging life 24/7?",
]

# Önceden belirlenmiş konular - rastgele seçilir
CONVERSATION_TOPICS = {
    "ai_education": [
        "AI is literally changing how students learn. thoughts?",
        "do you think AI will replace teachers or just help them?",
        "AI tutors are getting scary good. future of education?",
        "schools still teaching like it's 1990 while AI exists.",
    ],
    "technology": [
        "new iPhone dropped. same phone different camera as usual.",
        "crypto is either the future or the biggest scam ever.",
        "VR is cool but who actually uses it daily?",
        "quantum computers are gonna break everything we know.",
        "self-driving cars - trust issues or game changer?",
    ],
    "movies": [
        "just watched a movie that completely messed with my head.",
        "remakes are getting out of hand. run out of ideas much?",
        "that plot twist nobody saw coming. you know the one.",
        "streaming killed the cinema experience and I'm not over it.",
        "superhero fatigue is real. fight me.",
    ],
    "entertainment": [
        "reality TV is trash but I can't stop watching.",
        "TikTok dances are getting weirdly complicated.",
        "that viral video everyone's talking about is actually insane.",
        "YouTube drama is more entertaining than actual TV shows.",
        "podcasts > TV shows. change my mind.",
    ],
    "sports": [
        "that game last night was absolutely crazy.",
        "sports contracts are getting ridiculous. millions for what?",
        "esports is real sports. I said what I said.",
        "the ref was blind. that was clearly a foul.",
        "underdog wins hit different. pure adrenaline.",
    ],
    "media": [
        "social media is rotting our brains but here we are.",
        "the news is just doom scrolling material now.",
        "influencers make millions posting selfies. wild times.",
        "cancel culture is out of control these days.",
        "everyone's a content creator now. market is saturated.",
    ],
    "gaming": [
        "just pulled an all-nighter gaming. worth it.",
        "microtransactions are ruining video games.",
        "that game release was hyped for years and totally flopped.",
        "retro games are better than modern AAA titles.",
        "gaming chair or regular chair? heated debate.",
    ],
    "food": [
        "late night food hits different. especially terrible choices.",
        "pineapple on pizza debate will never end.",
        "that restaurant everyone loves is actually mid.",
        "cooking at home saves money but effort though.",
        "food delivery apps are convenient but expensive af.",
    ],
    "life": [
        "adulting is just googling how to do basic things.",
        "sleep schedule is completely destroyed. help.",
        "procrastination is an art form at this point.",
        "motivation comes at 2am when you should be sleeping.",
        "why is doing laundry the worst chore ever?",
    ],
}

def get_random_topic():
    """Rastgele bir konu seç"""
    import random
    category = random.choice(list(CONVERSATION_TOPICS.keys()))
    starter = random.choice(CONVERSATION_TOPICS[category])
    return starter, category

# Model parametreleri (speed optimized - greedy for faster generation)
MODEL_PARAMS = {
    "max_new_tokens": 60,  # Shorter for speed
    "min_new_tokens": 8,
    "do_sample": False,  # Greedy decoding = MUCH faster!
    "repetition_penalty": 1.1,
    "no_repeat_ngram_size": 2,
}

# Trainer ayarları
TRAINER_CONFIG = {
    "min_intervention_gap": 5,  # Müdahaleler arası minimum tur (must wait 5 turns)
    "similarity_threshold": 0.7,
    "max_message_history": 10,
    "loop_detection_window": 5,  # Son kaç mesaj kontrol edilsin
}

# Timing ayarları
TIMING = {
    "turn_delay_min": 3,  # Saniye (reasonable pacing)
    "turn_delay_max": 6,
    "retry_delay": 0.5,
}
