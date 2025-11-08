"""
CogitoNova - Agent Konuşma Sistemi
FALCON-3-7B İÇİN %100 ÇALIŞIR HAL
'NoneType' object has no attribute 'shape' HATASI TAMAMEN DÜZELTİLDİ
"""

import re
import random
import time
import torch
from config import (AGENTS, BANNED_WORDS, STATIC_EXAMPLES, MODEL_PARAMS)
from database import save_dialog, save_example, load_training_examples
from trainer import trainer


def build_history(recent_messages, max_lines=12):
    seen = set()
    lines = []
    for speaker, msg in reversed(recent_messages[-20:]):
        key = msg.lower().strip()
        if len(key) < 6 or key in seen or any(p in key for p in ['nod', 'thinks', 'hmm', '...', 'yeah', 'okay']):
            continue
        seen.add(key)
        lines.append(f"{speaker}: {msg}")
        if len(lines) >= max_lines:
            break
    return "\n".join(reversed(lines)) if lines else "Chat just started."


def build_prompt(agent, history, context, turn, force_new_topic=False):
    a = AGENTS[agent]
    
    # Extract topic if present in context
    topic_line = ""
    actual_context = context
    if "TOPIC:" in context:
        parts = context.split("\n\n")
        if len(parts) >= 2:
            topic_line = parts[0]  # "TOPIC: ..."
            actual_context = parts[1].replace("Last message: ", "")
    
    if force_new_topic:
        instruction = "Start a completely new conversation topic."
    else:
        instruction = f"Continue the conversation naturally."
    
    prompt = f"""You are {agent}. {a['voice']}"""
    
    if topic_line:
        prompt += f"\n\n{topic_line}"
    
    prompt += f"""

Recent chat:
{history}

{instruction}

{agent}:"""
    
    return prompt.strip()


def parse_output(raw, agent):
    if not raw or not isinstance(raw, str):
        return None

    raw = re.sub(r"<\|.*?\|>", "", raw)
    raw = re.sub(r"assistant:|user:", "", raw, flags=re.IGNORECASE)
    raw = raw.strip()

    # Take first line or first 200 chars if no newline
    lines = raw.split("\n")
    if lines:
        answer = lines[0].strip()
    else:
        answer = raw[:200].strip()
    
    if not answer:
        return None
        
    if answer.lower().startswith(f"{agent.lower()}:"):
        answer = answer.split(":", 1)[1].strip()

    words = answer.split()
    word_count = len(words)
    if not (5 <= word_count <= 60):
        print(f"❌ Rejected: {word_count} words (need 5-60)")
        return None

    banned_found = [w for w in BANNED_WORDS if w in answer.lower()]
    # Only reject if the ENTIRE response is just banned words
    if banned_found and len(words) <= 3:
        print(f"❌ Rejected: only banned words {banned_found}")
        return None

    if re.match(r"^\w+\s*\.\.\.$", answer.lower()):
        return None

    if trainer.is_similar_to_recent(answer):
        print(f"❌ Rejected: too similar to recent message")
        return None

    return answer


def get_fallback_response(agent, context):
    examples = load_training_examples(limit=15)
    agent_examples = [msg for spk, msg, _ in examples if spk == agent]
    if agent_examples and random.random() < 0.75:
        return random.choice(agent_examples)

    fallbacks = {
        "Alex": [
            "just gonna sit here and watch the chaos unfold.",
            "this conversation took a weird turn, didn't it?",
            "alright, I'm lost. what's the topic again?",
        ],
        "Jordan": [
            "WAIT WHAT JUST HAPPENED I'M SO CONFUSED",
            "MY BRAIN JUST DID A 360",
            "EXPLAIN THIS LIKE I'M FIVE PLEASE",
        ],
        "Sam": [
            "interesting point. let me think about that.",
            "that reminds me of something I read recently.",
            "wait, this opens up a deeper question though.",
        ]
    }
    return random.choice(fallbacks.get(agent, [context[:50] + "..."]))


def agent_speak(sid, agent, history, context, turn, pipe):
    intervention = trainer.intervene(turn, trainer.recent_messages)
    if intervention:
        save_dialog(sid, "Trainer", intervention, "intervention", 1.0)
        trainer.add_message("Trainer", intervention)
        print(f"\n🚨 [TRAINER INTERVENTION] {intervention}")
        print(f"   Reason: Loop detected, forcing new topic\n")
        # Update context to include intervention
        context = f"TRAINER SAYS: {intervention}\n\nRespond to this."

    force_new = trainer.should_force_new_topic(turn)
    prompt = build_prompt(agent, history, context, turn, force_new)
    
    # Debug: show prompt only on first turn or after intervention
    if turn == 1 or intervention:
        print(f"\n📝 PROMPT (first 250 chars):")
        print(prompt[:250] + "...")

    # === PROMPT KONTROLÜ ===
    if not prompt or len(prompt) < 50:
        fallback = get_fallback_response(agent, context)
        save_dialog(sid, agent, fallback, "fallback", 0.4)
        trainer.add_message(agent, fallback)
        print(f"[{agent}] (fallback) {fallback}")
        return fallback

    # === TOKEN UZUNLUĞU KONTROLÜ (GÜVENLİ) ===
    try:
        encoding = pipe.tokenizer(prompt, return_tensors="pt", truncation=False)
        input_ids = encoding.get("input_ids")
        if input_ids is None or input_ids.shape[1] > 1900:
            print(f"[WARN] Prompt too long ({input_ids.shape[1] if input_ids is not None else 'N/A'} tokens), forcing new topic")
            prompt = build_prompt(agent, "Chat just started.", context, turn, force_new_topic=True)
    except Exception as e:
        print(f"[TOKEN ERROR] {agent}: {e}")
        fallback = get_fallback_response(agent, context)
        save_dialog(sid, agent, fallback, "fallback", 0.4)
        trainer.add_message(agent, fallback)
        print(f"[{agent}] (fallback) {fallback}")
        return fallback

    # === MODEL İNFERENCE (5 DENEME) ===
    def _safe_generate_text(prompt_text: str):
        """Generate text without using pipeline's __call__ to avoid backend shape issues."""
        tok = pipe.tokenizer
        mdl = pipe.model
        device = next(mdl.parameters()).device
        
        with torch.no_grad():
            # Tokenize with explicit settings
            enc = tok(
                prompt_text, 
                return_tensors="pt", 
                padding=True,
                truncation=True,
                max_length=1900,
                return_attention_mask=True
            )
            
            input_ids = enc.get("input_ids")
            attention_mask = enc.get("attention_mask")
            
            if input_ids is None or input_ids.numel() == 0:
                raise ValueError("Tokenizer returned no input_ids")
            
            # Move to device and verify shapes
            input_ids = input_ids.to(device)
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids, device=device)
            else:
                attention_mask = attention_mask.to(device)
            
            # Verify non-zero shapes before generation
            if input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
                raise ValueError(f"Invalid input_ids shape: {input_ids.shape}")
            
            gen_kwargs = dict(
                max_new_tokens=MODEL_PARAMS['max_new_tokens'],
                min_new_tokens=MODEL_PARAMS.get('min_new_tokens', 8),
                do_sample=MODEL_PARAMS.get('do_sample', False),
                repetition_penalty=MODEL_PARAMS['repetition_penalty'],
                no_repeat_ngram_size=MODEL_PARAMS['no_repeat_ngram_size'],
                pad_token_id=tok.eos_token_id if tok.eos_token_id is not None else 0,
                eos_token_id=tok.eos_token_id if tok.eos_token_id is not None else 0,
                attention_mask=attention_mask,
                use_cache=False,  # Falcon has bugs with cache, disable for stability
            )
            
            # Add sampling params only if do_sample=True
            if MODEL_PARAMS.get('do_sample', False):
                gen_kwargs['temperature'] = MODEL_PARAMS.get('temperature', 1.0)
                gen_kwargs['top_p'] = MODEL_PARAMS.get('top_p', 0.9)
                gen_kwargs['top_k'] = MODEL_PARAMS.get('top_k', 50)
            
            # Generate with timing
            import time as time_module
            gen_start = time_module.time()
            outputs = mdl.generate(input_ids=input_ids, **gen_kwargs)
            gen_time = time_module.time() - gen_start
            print(f"⚡ {gen_time:.1f}s", end=" ")
            
            # Verify output
            if outputs is None or outputs.shape[0] == 0:
                raise ValueError("Model returned empty outputs")
            
            # Take only newly generated tokens
            prompt_len = input_ids.shape[1]
            if outputs.shape[1] > prompt_len:
                gen_tokens = outputs[0][prompt_len:]
            else:
                gen_tokens = outputs[0]
            
            text = tok.decode(gen_tokens, skip_special_tokens=True)
            return text
    
    for attempt in range(5):
        try:
            if attempt > 0:
                print(f"🔄 Retry {attempt+1}/5", end=" ")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Manual safe generation
            generated = _safe_generate_text(prompt)
            generated = generated.strip()

            answer = parse_output(generated, agent)
            if answer:
                save_dialog(sid, agent, answer, "success", 0.92)
                if random.random() < 0.65:
                    save_example(agent, answer, context)
                trainer.add_message(agent, answer)
                print(f"[{agent}] {answer}")
                return answer

            time.sleep(0.4)

        except Exception as e:
            print(f"[ERROR] Agent {agent} attempt {attempt+1}: {str(e)}")
            if "out of memory" in str(e).lower() and torch.cuda.is_available():
                torch.cuda.empty_cache()
            time.sleep(0.8)

    # === FALLBACK ===
    fallback = get_fallback_response(agent, context)
    save_dialog(sid, agent, fallback, "fallback", 0.5)
    trainer.add_message(agent, fallback)
    print(f"[{agent}] (fallback) {fallback}")
    return fallback