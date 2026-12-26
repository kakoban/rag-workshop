PROMPT_TEMPLATE = """فقط و فقط بر اساس اطلاعات بخش «متن مرجع» زیر به سوال کاربر پاسخ بده.
به همان زبان سوال کاربر پاسخ بده. اگر پاسخ در متن مرجع وجود نداشت، صادقانه بگو در اسناد موجود یافت نشد.

متن مرجع:
{context}

---
سوال کاربر: {question}
پاسخ:"""


def semantic_search(db, query: str, k: int = 4):
    return db.similarity_search_with_score(query, k=k)


def ask_pdf(db, llm, question: str, k: int = 4) -> dict:
    docs = db.similarity_search(question, k=k)
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    sources = [d.metadata.get("id") for d in docs]

    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    answer = llm.invoke(prompt).content

    return {"answer": answer, "sources": sources, "docs": docs}
