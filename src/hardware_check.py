import platform
import shutil
import subprocess
import requests
import psutil


def _get_nvidia_vram_gb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            encoding="utf-8",
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            name, vram_mb = out.split(", ")
            return name.strip(), round(int(vram_mb) / 1024, 1)
    except Exception:
        pass
    return None, 0.0


def _is_ollama_running(ollama_url: str) -> bool:
    try:
        return requests.get(ollama_url, timeout=2).status_code == 200
    except Exception:
        return False


def check_system_feasibility(ollama_url: str = "http://localhost:11434") -> dict:
    ram = psutil.virtual_memory()
    total_ram = round(ram.total / (1024 ** 3), 1)
    avail_ram = round(ram.available / (1024 ** 3), 1)
    free_disk = round(shutil.disk_usage(".").free / (1024 ** 3), 1)
    gpu_name, vram_gb = _get_nvidia_vram_gb()
    ollama_cli = shutil.which("ollama") is not None
    ollama_up = _is_ollama_running(ollama_url)

    print("=" * 55)
    print("🖥️  گزارش امکان‌سنجی سخت‌افزار")
    print("=" * 55)
    print(f"• سیستم‌عامل     : {platform.system()} {platform.release()}")
    print(f"• پردازنده       : {psutil.cpu_count(logical=True)} هسته منطقی")
    print(f"• رم (RAM)       : کل {total_ram} GB | آزاد {avail_ram} GB")
    print(f"• گرافیک (GPU)   : {f'{gpu_name} ({vram_gb} GB VRAM)' if gpu_name else 'ندارد (اجرا روی CPU)'}")
    print(f"• فضای خالی دیسک : {free_disk} GB")
    print(f"• وضعیت Ollama   : CLI={'✅' if ollama_cli else '❌'} | سرور={'🟢 روشن' if ollama_up else '🔴 خاموش'}")
    print("-" * 55)

    if free_disk < 5 or total_ram < 7.5:
        cfg = {
            "tier": "D",
            "mode": "cloud",
            "embed_model": "models/gemini-embedding-001",
            "chat_model": "gemini-2.5-flash",
            "commands": [],
        }
        print("🔴 سطح D (فقط ابری): سخت‌افزار برای مدل لوکال کافی نیست. از مسیر Cloud استفاده می‌شود.")
    elif vram_gb >= 6 or (platform.system() == "Darwin" and total_ram >= 16) or total_ram >= 30:
        cfg = {
            "tier": "A",
            "mode": "local",
            "embed_model": "bge-m3",
            "chat_model": "qwen2.5:7b",
            "commands": ["ollama pull bge-m3", "ollama pull qwen2.5:7b"],
        }
        print("🟢 سطح A (لوکال قوی): اجرای کامل و روان مدل‌های لوکال.")
    elif vram_gb >= 3.5 or (total_ram >= 14 and avail_ram >= 5.5):
        cfg = {
            "tier": "B",
            "mode": "local",
            "embed_model": "bge-m3",
            "chat_model": "qwen2.5:3b",
            "commands": ["ollama pull bge-m3", "ollama pull qwen2.5:3b"],
        }
        print("🟡 سطح B (لوکال سبک): اجرای کامل با مدل چت سبک‌تر.")
    else:
        cfg = {
            "tier": "C",
            "mode": "hybrid",
            "embed_model": "nomic-embed-text",
            "chat_model": "gemini-2.5-flash",
            "commands": ["ollama pull nomic-embed-text"],
        }
        print("🟠 سطح C (ترکیبی / Hybrid): وکتورسازی لوکال + چت‌بات ابری.")

    if cfg["commands"]:
        print("👉 دستورات مورد نیاز در ترمینال:")
        for cmd in cfg["commands"]:
            print(f"   {cmd}")
    if avail_ram < 4 and cfg["mode"] != "cloud":
        print("⚠️ هشدار: رم آزاد فعلی کم است؛ برنامه‌های اضافه را ببندید.")
    print("=" * 55)

    cfg["ollama_url"] = ollama_url
    return cfg
