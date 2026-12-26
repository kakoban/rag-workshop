# 🏛️ کارگاه جامع RAG: وکتورسازی اسناد PDF، جستجوی معنایی و بازرتبه‌بندی (Reranker)

این مخزن نسخه آموزشی و خام پروژه کارگاه **RAG (Retrieval-Augmented Generation)** است که برای اجرا و یادگیری گام‌به‌گام در **Jupyter Notebook** آماده شده است.

---

## 📁 ساختار پروژه

```text
.
├── agi_teaching_edition_v2.ipynb   # نوت‌بوک اصلی کارگاه (فصل ۰ تا ۳ با توضیحات و کد کامل)
├── data/                           # پوشه اسناد PDF ورودی
│   └── آیین نامه تضمین معاملات دولتی.pdf
├── src/                            # ماژول‌های پایتون تفکیک‌شده پروژه
│   ├── hardware_check.py           # بررسی سخت‌افزار (RAM / GPU / Ollama) و انتخاب حالت اجرا
│   ├── providers.py                # اتصال به مدل‌های Embedding و Chat (لوکال و ابری)
│   ├── vectorize.py                # خواندن PDF، چانک‌بندی و ذخیره در ChromaDB
│   └── rag_engine.py               # جستجوی معنایی و موتور پرسش‌وپاسخ RAG
├── .env                            # فایل کلیدهای API (به‌صورت عمدی خالی است؛ کلید خودتان را وارد کنید)
├── .env.example                    # نمونه الگوی فایل تنظیمات
├── requirements.txt                # کتابخانه‌های موردنیاز پایتون
└── README.md                       # راهنمای راه‌اندازی و اجرا
```

---

## 🚀 مراحل راه‌اندازی و اجرای نوت‌بوک در Jupyter

### ۱. ساخت محیط مجازی و نصب کتابخانه‌ها
در ترمینال وارد پوشه پروژه شوید و پیش‌نیازها را نصب کنید:

```bash
python -m venv .venv
# فعال‌سازی در ویندوز (PowerShell):
.venv\Scripts\Activate.ps1
# یا در لینوکس / مک:
# source .venv/bin/activate

pip install -r requirements.txt
```

*(در صورت استفاده از Conda نیز می‌توانید یک محیط با پایتون `3.11` بسازید و سپس `pip install -r requirements.txt` را اجرا کنید.)*

### ۲. تنظیم فایل `.env` (بسیار مهم)
فایل `.env` موجود در ریشه پروژه به‌صورت عمدی **خالی** قرار داده شده است.
- اگر می‌خواهید پروژه را **۱۰۰٪ لوکال و آفلاین (با Ollama)** اجرا کنید، نیازی به پر کردن کلیدهای ابری ندارید.
- اگر می‌خواهید از **بخش‌های ابری یا هیبریدی** (مانند OpenRouter، Google Gemini، Groq و...) استفاده کنید، فایل `.env` را با یک ویرایشگر متن باز کرده و کلیدهای API شخصی خودتان را در آن قرار دهید.

#### نمونه فرمت فرضی فایل `.env`
فایل `.env` شما باید دقیقاً با چنین ساختاری پر شود *(مقادیر زیر صرفاً فرضی و نمایشی هستند؛ کلید واقعی خودتان را جایگزین کنید)*:

```env
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
GEMINI_API_KEY=AIzaSyxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
COHERE_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
JINA_API_KEY=jina_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
OPENAI_API_KEY=sk-proj-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
XAI_API_KEY=xai-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
OLLAMA_URL=http://localhost:11434
```

> ⚠️ **نکته امنیتی:** پس از وارد کردن کلیدهای شخصی خودتان در `.env`، هرگز آن را در مخازن عمومی گیت‌هاب منتشر (Push) نکنید.

### ۳. آماده‌سازی Ollama (برای اجرای لوکال)
برای اجرای بخش‌های آفلاین (فصل ۱ و حالت لوکال):
1. نرم‌افزار **Ollama** را از [ollama.com](https://ollama.com) نصب و اجرا کنید.
2. مدل‌های پیشنهادی کارگاه را دانلود کنید (نوت‌بوک در سلول ۰ بر اساس سخت‌افزار شما مدل مناسب را پیشنهاد می‌دهد):
   ```bash
   ollama pull bge-m3
   ollama pull qwen2.5:7b
   ```
   *(برای سیستم‌های با VRAM کمتر، نوت‌بوک به‌طور خودکار مدل سبک‌تر مثل `qwen2.5:3b` یا حالت `hybrid` را پیشنهاد می‌دهد.)*

### ۴. اجرای پروژه در ژوپیتر
در ترمینال داخل پوشه پروژه دستور زیر را بزنید:

```bash
jupyter notebook
```

سپس فایل **`agi_teaching_edition_v2.ipynb`** را باز کنید و سلول‌ها را **به ترتیب از سلول ۰ تا انتها** اجرا (Run) کنید تا خروجی‌ها، تست سخت‌افزار، بردارهای امبدینگ، وکتورسازی فایل PDF داخل `data/`، آزمایشگاه مقایسه Reranker و چت‌بات تعاملی را به‌صورت زنده مشاهده کنید.

---

## 📚 مرور سرفصل‌های نوت‌بوک `agi_teaching_edition_v2.ipynb`

- **فصل ۰ — زیرساخت و امکان‌سنجی:** بررسی خودکار RAM، کارت گرافیک (VRAM)، فضای دیسک، چک‌لیست کتابخانه‌ها و سلامت سرویس Ollama.
- **فصل ۱ — RAG ۱۰۰٪ لوکال از صفر:** درک عملی Embedding و شباهت کسینوسی بدون فریم‌ورک، خواندن PDF فارسی و اصلاح خودکار جهت متن با PyMuPDF، چانک‌بندی، ذخیره در `ChromaDB` و چت‌بات تعاملی آفلاین.
- **فصل ۲ — معماری سه‌لایه و ابری/هیبریدی:** مدیریت امن کلیدها با `.env`، پیاده‌سازی `UniversalEmbeddings` با کش دیسک، بازیابی دو‌مرحله‌ای (`Recall` و `Precision`)، Reranker با LLM، بنچمارک مدل‌ها و پنل تعاملی زنده.
- **فصل ۳ — Reranker تخصصی لوکال (BGE Cross-Encoder):** اجرای مدل `BAAI/bge-reranker-v2-m3` روی PyTorch، مقایسه رتبه‌بندی `Bi-Encoder` در برابر `Cross-Encoder` و تمرین‌های عملی دانشجویان.

---

## 📄 اسناد آزمایشی (`data/`) و کدهای ماژولار (`src/`)
- به‌طور پیش‌فرض فایل نمونه `آیین نامه تضمین معاملات دولتی.pdf` در پوشه `data/` قرار دارد. می‌توانید فایل‌های PDF متنی (اسکن‌نشده) دلخواه خودتان را هم به همین پوشه اضافه کنید.
- پوشه `src/` نسخه ماژولار و قابل‌استفاده مجدد توابع پایه (`hardware_check`، `providers`، `vectorize`، `rag_engine`) را در اختیار شما می‌گذارد تا در پروژه‌های مستقل یا سرویس‌های بک‌اند (مانند FastAPI) از آن استفاده کنید.
