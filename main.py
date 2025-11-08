"""
CogitoNova - Ana Uygulama
Otonom AI Sohbet Sistemi
"""

import os
import threading
import time
import random
import atexit
import torch
import numpy as np
from collections import defaultdict
from datetime import datetime, timezone

# FastAPI
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.templating import Jinja2Templates

# Transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig

# Yerel modüller
from config import (MODEL_NAME, CACHE_DIR, OFFLOAD_DIR, STATIC_DIR, TEMPLATES_DIR,
                   AGENTS, AGENT_ORDER, TIMING, SESSION_DB)
from database import (init_databases, get_session, create_session, update_session,
                     get_recent_dialogs, get_intervention_count, load_training_examples,
                     save_dialog)
from agents import agent_speak, build_history
from visualizer import draw_network
from trainer import trainer


# GPU belleğini temizle
torch.cuda.empty_cache()

print("\n" + "="*60)
print("CogitoNova - Otonom AI Sohbet Sistemi")
print("="*60)
print(f"Model: {MODEL_NAME}")
print(f"Cache: {CACHE_DIR}")
print("="*60 + "\n")

# Veritabanlarını başlat
init_databases()

# Tokenizer yükle
print("[1/3] Tokenizer yükleniyor...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    cache_dir=CACHE_DIR,
    trust_remote_code=True
)
tokenizer.pad_token = tokenizer.eos_token

# Model konfigürasyonu - 4-bit quantization
print("[2/3] Model yükleniyor (4-bit quantized)...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    llm_int8_enable_fp32_cpu_offload=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="cuda",
    offload_folder=OFFLOAD_DIR,
    quantization_config=bnb_config,
    trust_remote_code=True,
    low_cpu_mem_usage=True,
)

# Ensure generation has valid pad/eos ids
try:
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.eos_token_id
    if getattr(model.config, "eos_token_id", None) is None:
        model.config.eos_token_id = tokenizer.eos_token_id
    if hasattr(model, "generation_config"):
        if getattr(model.generation_config, "pad_token_id", None) is None:
            model.generation_config.pad_token_id = tokenizer.eos_token_id
        if getattr(model.generation_config, "eos_token_id", None) is None:
            model.generation_config.eos_token_id = tokenizer.eos_token_id
except Exception:
    pass

# Set model to eval mode and disable gradients
model.eval()
for param in model.parameters():
    param.requires_grad = False

# Monkey-patch Falcon's cache conversion to handle None safely
if hasattr(model, "transformer") and hasattr(model.transformer, "_convert_to_rw_cache"):
    original_convert = model.transformer._convert_to_rw_cache
    def safe_convert_to_rw_cache(past_key_values):
        if past_key_values is None:
            return None
        # Check if any element is None before conversion
        try:
            for layer_past in past_key_values:
                if layer_past is None or layer_past[0] is None:
                    return None
        except (TypeError, IndexError):
            return None
        return original_convert(past_key_values)
    model.transformer._convert_to_rw_cache = safe_convert_to_rw_cache
    print("✓ Falcon cache bug patched")

# Pipeline oluştur
print("[3/3] Pipeline oluşturuluyor...")
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    return_full_text=False,
    pad_token_id=tokenizer.eos_token_id
)

# Aktivasyon logger
act_log = defaultdict(list)
act_lock = threading.Lock()


def _safe_mean_from_output(output):
    """Try to extract a float mean from various output structures.
    Supports torch tensors, numpy arrays, tuples/lists/dicts containing such.
    Returns None if not possible."""
    try:
        if output is None:
            return None
        # Torch tensor
        if hasattr(output, "detach") and hasattr(output, "cpu"):
            arr = output.detach().cpu().numpy()
            return float(np.mean(arr)) if getattr(arr, "size", 0) else None
        # Numpy array
        if hasattr(output, "dtype") and hasattr(output, "shape"):
            return float(np.mean(output)) if getattr(output, "size", 0) else None
        # Tuple/List: scan elements
        if isinstance(output, (tuple, list)):
            for elem in output:
                val = _safe_mean_from_output(elem)
                if val is not None:
                    return val
            return None
        # Dict: scan values
        if isinstance(output, dict):
            for v in output.values():
                val = _safe_mean_from_output(v)
                if val is not None:
                    return val
            return None
    except Exception:
        return None
    return None


def hook_factory(name):
    """Forward hook oluştur"""
    def hook(module, input, output):
        try:
            val = _safe_mean_from_output(output)
            if val is None:
                return
            with act_lock:
                act_log[name].append(val)
                if len(act_log[name]) > 100:
                    act_log[name] = act_log[name][-100:]
        except Exception:
            # Hook hatalarını sessizce yoksay
            pass
    return hook


def register_hooks(model):
    """Model'e hook'ları kaydet"""
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.MultiheadAttention)):
            module.register_forward_hook(hook_factory(name))


# Hooks are optional; enable with CN_ENABLE_HOOKS=1 to avoid rare None/.shape errors in some backends
if os.getenv("CN_ENABLE_HOOKS", "0") == "1":
    register_hooks(model)
    print("\n✓ Model hazır! (hooks: ON)\n")
else:
    print("\n✓ Model hazır! (hooks: OFF)\n")


def autonomous_loop():
    """
    Otonom sohbet döngüsü
    Ajanlar sırayla konuşur
    """
    from config import get_random_topic
    
    demo_sid = "autonomous_session"
    current_topic = None
    
    # Session kontrolü
    row = get_session(demo_sid)
    if not row:
        create_session(demo_sid)
        
        # Rastgele bir konu seç
        topic_starter, topic_category = get_random_topic()
        current_topic = topic_starter
        
        print(f"\n{'='*60}")
        print(f"📌 TOPIC: {topic_category.upper().replace('_', ' ')}")
        print(f"{'='*60}\n")
        
        # İlk mesaj olarak konuyu başlat
        save_dialog(demo_sid, "System", topic_starter, "topic", 1.0)
        trainer.add_message("System", topic_starter)
        print(f"[TOPIC] {topic_starter}\n")
        
        # Ajanlar giriş yapsın
        for agent in AGENT_ORDER:
            intro = AGENTS[agent]['intro']
            save_dialog(demo_sid, agent, intro, "intro", 1.0)
            trainer.add_message(agent, intro)
            print(f"[INTRO] {agent}: {intro}")
        
        time.sleep(3)
    else:
        # Retrieve existing topic from database
        dialogs = get_recent_dialogs(demo_sid, limit=50)
        for speaker, msg in dialogs:
            if speaker == "System":
                current_topic = msg
                break
    
    turn = 0
    
    while True:
        # Bekleme süresi (random)
        delay = random.uniform(TIMING['turn_delay_min'], TIMING['turn_delay_max'])
        time.sleep(delay)
        
        turn += 1
        agent_idx = (turn - 1) % len(AGENT_ORDER)
        agent = AGENT_ORDER[agent_idx]
        
        print(f"\n{'='*60}")
        print(f"Turn {turn:03d} → {agent}")
        print('='*60)
        
        # Son mesajları al
        recent = get_recent_dialogs(demo_sid, limit=30)
        
        # Geçmiş oluştur
        history = build_history(recent)
        
        # Context: topic + last message
        last_msg = recent[-1][1] if recent else "start"
        if current_topic:
            context = f"TOPIC: {current_topic}\n\nLast message: {last_msg}"
        else:
            context = last_msg
        
        # Agent konuşsun
        answer = agent_speak(demo_sid, agent, history, context, turn, pipe)
        
        # Session güncelle
        update_session(demo_sid, agent, turn)
        
        # Görselleştir
        draw_network(act_log, agent, turn)
        
        print(f"✓ {agent}: {answer}")


# FastAPI uygulaması
app = FastAPI(title="CogitoNova")
templates = Jinja2Templates(directory=TEMPLATES_DIR)


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Ana dashboard"""
    demo_sid = "autonomous_session"
    
    # Session bilgisi
    row = get_session(demo_sid)
    if not row:
        create_session(demo_sid)
        row = (None, 0)
    
    turn = row[1]
    current_speaking = AGENT_ORDER[turn % len(AGENT_ORDER)] if turn > 0 else "Alex"
    
    # Son mesajlar
    messages = get_recent_dialogs(demo_sid, limit=40)
    
    # Başlangıç konusunu bul
    current_topic = "General Chat"
    if messages:
        for speaker, msg in messages:
            if speaker == "System":
                current_topic = msg[:50] + "..." if len(msg) > 50 else msg
                break
    
    # İstatistikler
    interventions = get_intervention_count()
    examples = load_training_examples(limit=5)
    
    return templates.TemplateResponse("dashboard.html", {
        "request": request,
        "agents": AGENTS,
        "log": messages,
        "turn": turn,
        "current_speaking": current_speaking,
        "current_topic": current_topic,
        "examples": examples,
        "interventions": interventions,
    })


@app.get("/img/{agent}_latest.png")
async def get_image(agent: str):
    """Agent görselini döndür"""
    path = f"{STATIC_DIR}/{agent}_latest.png"
    
    if not os.path.exists(path):
        # Placeholder oluştur
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(2, 2), facecolor="#000")
        ax.text(0.5, 0.5, agent, ha='center', va='center', 
                color='#0ff', fontsize=20)
        ax.axis("off")
        plt.savefig(path, facecolor="#000")
        plt.close()
    
    return FileResponse(path)


# Dashboard HTML
dashboard_html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>CogitoNova - Real Talk</title>
<meta http-equiv="refresh" content="8">
<style>
:root{
  --bg:#0a0a0a;
  --fg:#0ff;
  --card:#111;
  --border:#0ff;
  --mono:'Courier New',monospace;
}
*{box-sizing:border-box;margin:0;padding:0;}
body{
  background:var(--bg);
  color:var(--fg);
  font-family:var(--mono);
  display:flex;
  flex-direction:column;
  height:100vh;
  overflow:hidden;
}
header{
  padding:1.2rem;
  text-align:center;
  border-bottom:2px solid var(--border);
  background:#000;
}
h1{
  font-size:2rem;
  text-shadow:0 0 10px var(--fg);
  letter-spacing:2px;
}
.subtitle{font-size:0.9rem;color:#999;margin-top:0.3rem;}
.main{
  flex:1;
  display:flex;
  gap:1.2rem;
  padding:1.2rem;
  overflow:hidden;
}
.left{flex:2.5;display:flex;flex-direction:column;gap:1rem;}
.grid{
  display:grid;
  grid-template-columns:repeat(3,1fr);
  gap:1rem;
}
.card{
  background:var(--card);
  border:2px solid var(--border);
  border-radius:8px;
  padding:1rem;
  text-align:center;
  transition:all 0.3s;
}
.card:hover{
  transform:translateY(-3px);
  box-shadow:0 0 20px rgba(0,255,255,0.3);
}
.card h3{
  font-size:1.3rem;
  margin-bottom:0.8rem;
  color:var(--fg);
}
.card img{
  width:100%;
  border-radius:6px;
  margin:0.8rem 0;
  border:1px solid #333;
}
.voice{
  font-size:0.75rem;
  color:#888;
  font-style:italic;
}
.speaking{
  color:#0f0;
  font-weight:bold;
  margin-top:0.6rem;
  font-size:0.85rem;
  animation:pulse 1.5s infinite;
}
@keyframes pulse{
  0%,100%{opacity:1;}
  50%{opacity:0.5;}
}
.chat{
  background:var(--card);
  border:2px solid var(--border);
  border-radius:8px;
  padding:1rem;
  flex:1;
  display:flex;
  flex-direction:column;
  min-height:0;
}
.chat h2{
  font-size:1.1rem;
  margin-bottom:0.8rem;
  color:var(--fg);
}
#log{
  flex:1;
  overflow-y:auto;
  background:#000;
  border-radius:6px;
  padding:0.8rem;
  font-size:0.9rem;
}
#log::-webkit-scrollbar{width:8px;}
#log::-webkit-scrollbar-track{background:#111;}
#log::-webkit-scrollbar-thumb{background:#0ff;border-radius:4px;}
.msg{
  margin:6px 0;
  padding:8px 12px;
  border-radius:8px;
  max-width:95%;
  word-break:break-word;
  animation:fadeIn 0.3s;
}
@keyframes fadeIn{
  from{opacity:0;transform:translateY(10px);}
  to{opacity:1;transform:translateY(0);}
}
.alex{background:#8a8aff;color:#000;}
.jordan{background:#ff6b6b;color:#fff;}
.sam{background:#ffd15d;color:#000;}
.trainer{background:#0f0;color:#000;font-weight:bold;}
.system{background:#00d4ff;color:#000;font-weight:bold;border:2px solid #fff;}
.right{flex:1;display:flex;flex-direction:column;gap:1rem;}
.panel{
  background:var(--card);
  border:2px solid var(--border);
  border-radius:8px;
  padding:1.2rem;
  overflow-y:auto;
}
.panel h3{
  font-size:1.1rem;
  margin-bottom:0.8rem;
  color:var(--fg);
  border-bottom:1px solid #333;
  padding-bottom:0.5rem;
}
.panel ul{
  list-style:none;
  font-size:0.85rem;
}
.panel li{
  padding:0.4rem 0;
  color:#aaa;
}
.panel li strong{color:var(--fg);}
footer{
  padding:0.8rem;
  text-align:center;
  font-size:0.75rem;
  color:#666;
  border-top:1px solid #333;
}
.clock{color:#0ff;font-weight:bold;}
</style>
</head>
<body>
<header>
  <h1>⚡ COGITONOVA ⚡</h1>
  <div class="subtitle">Autonomous AI Conversation | Falcon-7B | Active Trainer</div>
</header>

<div class="main">
  <div class="left">
    <div class="grid">
      {% for name, data in agents.items() %}
      <div class="card">
        <h3>{{ name }}</h3>
        <img src="/img/{{ name }}_latest.png" alt="{{ name }}">
        <div class="voice">{{ data.voice }}</div>
        {% if current_speaking == name %}
        <div class="speaking">● SPEAKING NOW</div>
        {% else %}
        <div class="voice" style="margin-top:0.6rem;">waiting...</div>
        {% endif %}
      </div>
      {% endfor %}
    </div>
    
    <div class="chat">
      <h2>💬 Live Conversation</h2>
      <div id="log">
        {% for speaker, text in log %}
        <div class="msg {{ speaker.lower() }}">
          <strong>{{ speaker }}:</strong> {{ text }}
        </div>
        {% endfor %}
      </div>
    </div>
  </div>
  
  <div class="right">
    <div class="panel">
      <h3>🤖 AI Trainer</h3>
      <ul>
        <li><strong>Status:</strong> ACTIVE</li>
        <li><strong>Interventions:</strong> {{ interventions }}</li>
        <li><strong>Mode:</strong> Loop Prevention</li>
      </ul>
    </div>
    
    <div class="panel">
      <h3>📊 Session Info</h3>
      <ul>
        <li><strong>Turn:</strong> {{ turn }}</li>
        <li><strong>Speaking:</strong> {{ current_speaking }}</li>
        <li><strong>Topic:</strong> {{ current_topic }}</li>
        <li><strong>Model:</strong> Falcon-7B (4-bit)</li>
      </ul>
    </div>
    
    <div class="panel" style="flex:1;">
      <h3>💾 Training Examples</h3>
      <ul>
        {% for speaker, msg, ctx in examples[:3] %}
        <li><strong>{{ speaker }}:</strong> {{ msg[:50] }}...</li>
        {% endfor %}
      </ul>
    </div>
  </div>
</div>

<footer>
  <span class="clock" id="clock"></span> | 
  CogitoNova v2.0 | No More Loops
</footer>

<script>
function updateClock() {
  document.getElementById('clock').textContent = new Date().toLocaleTimeString();
}
setInterval(updateClock, 1000);
updateClock();
</script>
</body>
</html>"""

# Template dosyasını oluştur
with open(os.path.join(TEMPLATES_DIR, "dashboard.html"), "w", encoding="utf-8") as f:
    f.write(dashboard_html)


def cleanup_session():
    """Çıkışta session DB'yi temizle"""
    if os.path.exists(SESSION_DB):
        try:
            os.remove(SESSION_DB)
        except:
            pass


atexit.register(cleanup_session)


if __name__ == "__main__":
    import uvicorn
    
    # Otonom döngüyü başlat
    threading.Thread(target=autonomous_loop, daemon=True).start()
    
    print("\n" + "="*60)
    print("✓ CogitoNova BAŞLATILDI")
    print("="*60)
    print("→ Dashboard: http://localhost:8000")
    print("→ Trainer: ACTIVE (Loop Prevention)")
    print("→ Model: Falcon-7B (4-bit quantized)")
    print("="*60 + "\n")
    
    # FastAPI sunucusunu başlat
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
