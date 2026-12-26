import os
import shutil
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma


def load_pdfs(data_dir: str = "data"):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"❌ پوشه '{data_dir}' پیدا نشد.")
    pages = PyPDFDirectoryLoader(data_dir).load()
    if not pages:
        raise ValueError(f"❌ هیچ فایل PDF در پوشه '{data_dir}' وجود ندارد.")
    empty_pages = sum(1 for p in pages if len(p.page_content.strip()) < 20)
    if empty_pages == len(pages):
        print("⚠️ هشدار: متن استخراج‌شده خالی است! احتمالاً PDF شما اسکن‌شده (عکسی) است.")
    return pages


def split_documents(pages, chunk_size: int = 800, chunk_overlap: int = 100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(pages)


def assign_deterministic_ids(chunks):
    last_page_id = None
    chunk_idx = 0
    for chunk in chunks:
        source = os.path.basename(chunk.metadata.get("source", "unknown"))
        page = chunk.metadata.get("page", 0)
        page_id = f"{source}:{page}"
        chunk_idx = chunk_idx + 1 if page_id == last_page_id else 0
        last_page_id = page_id
        chunk.metadata["id"] = f"{page_id}:{chunk_idx}"
    return chunks


def index_documents(chunks, embedding_fn, persist_dir: str, reset: bool = False):
    if reset and os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
        print(f"🗑️ دیتابیس قبلی در '{persist_dir}' پاک شد.")

    db = Chroma(persist_directory=persist_dir, embedding_function=embedding_fn)
    existing_ids = set(db.get(include=[])["ids"])
    new_chunks = [c for c in chunks if c.metadata["id"] not in existing_ids]

    if new_chunks:
        db.add_documents(new_chunks, ids=[c.metadata["id"] for c in new_chunks])
        print(f"✅ {len(new_chunks)} چانک جدید به '{persist_dir}' اضافه شد (قبلی‌ها: {len(existing_ids)}).")
    else:
        print(f"ℹ️ همه {len(existing_ids)} چانک قبلاً وکتور شده‌اند؛ مورد جدیدی اضافه نشد.")

    return db, len(new_chunks), len(existing_ids)
