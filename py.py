import io
import re
import pandas as pd
import streamlit as st
from docx import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="LegalMind AI — Персональний юридичний помічник",
    page_icon="⚖️",
    layout="wide",
)

# Демо-база актуальних норм законодавства України для RAG-пошуку
LAW_DB = [
    {
        "category": "Захист прав споживачів",
        "source": "Закон України «Про захист прав споживачів», ст. 8, 9",
        "keywords": "товар повернути гроші брак гарантія чек магазин 14 днів повернення обмін",
        "summary": (
            "Товар належної якості можна повернути або обміняти протягом 14 днів (не рахуючи дня покупки), "
            "якщо він не використовувався і збережено товарний вигляд та розрахунковий документ (чек). "
            "Якщо товар неналежної якості (з браком), споживач має право вимагати пропорційного зменшення ціни, "
            "безоплатного усунення недоліків або повернення коштів."
        ),
        "steps": [
            "Збережіть чек, квитанцію або виписку з банку, що підтверджує оплату.",
            "Напишіть письмову заяву продавцю у 2 примірниках із чіткою вимогою (обмін/повернення коштів).",
            "У разі відмови вимагайте письмову відмову з підписом і датою.",
            "Зверніться зі скаргою до Держпродспоживслужби (онлайн або письмово).",
        ],
    },
    {
        "category": "Трудове право",
        "source": "Кодекс законів про працю України (КЗпП), ст. 36, 38, 40, 41",
        "keywords": "робота звільнення роботодавець зарплата без попередження скорочення заява",
        "summary": (
            "Роботодавець не може звільнити працівника «одним днем» без законної підстави. "
            "Скорочення штату вимагає попередження щонайменше за 2 місяці. "
            "Працівник може звільнитися за власним бажанням, попередивши за 2 тижні (або швидше за поважних причин). "
            "У день звільнення мають виплатити всі належні кошти та видати документи."
        ),
        "steps": [
            "Не підписуйте заяву «за власним бажанням» або «за угодою сторін» під тиском.",
            "Вимагайте письмову копію наказу про звільнення із зазначенням конкретної статті КЗпП.",
            "Зафіксуйте факти порушень (листування, накази, графіки, платіжки).",
            "Зверніться до Держпраці або подайте позов до суду (строк — 1 місяць з дня вручення копії наказу).",
        ],
    },
    {
        "category": "Спадкове право",
        "source": "Цивільний кодекс України (ЦКУ), Книга 6, ст. 1268–1270",
        "keywords": "спадщина нотаріус заповіт спадкоємець 6 місяців квартира майно документи",
        "summary": (
            "Для прийняття спадщини необхідно подати заяву нотаріусу протягом 6 місяців з дня смерті спадкодавця. "
            "Якщо строк пропущено з поважних причин, його можна поновити через суд або за письмовою згодою інших спадкоємців, "
            "які вже прийняли спадщину."
        ),
        "steps": [
            "Отримайте свідоцтво про смерть спадкодавця.",
            "Зберіть документи: свій паспорт, РНОКПП, документи про родинні зв'язки (або заповіт) та документи на майно.",
            "Зверніться до державного або приватного нотаріуса за останнім місцем проживання померлого.",
            "Подайте заяву про прийняття спадщини до спливу 6-місячного строку.",
        ],
    },
    {
        "category": "Оренда та договори",
        "source": "Цивільний кодекс України (ЦКУ), гл. 58, 59 (ст. 810–826)",
        "keywords": "оренда квартира договір завдаток застава виселення ремонт господар орендар",
        "summary": (
            "У договорі оренди житла обов'язково мають бути визначені предмет (адреса, площа), розмір і порядок оплати, "
            "строк дії, умови повернення страхового депозиту (завдатку) та підстави дострокового розірвання. "
            "Одностороння зміна ціни без передбаченого договором порядку не допускається."
        ),
        "steps": [
            "Перевірте право власності орендодавця (витяг з реєстру речових прав).",
            "Складіть акт приймання-передачі квартири з фото стану меблів, техніки та показниками лічильників.",
            "Чітко пропишіть строк попередження про виїзд і умови повернення депозиту.",
            "Фіксуйте оплату переказами на картку/рахунок із призначенням платежу або розписками.",
        ],
    },
    {
        "category": "Звернення та скарги",
        "source": "Закон України «Про звернення громадян», ст. 5, 19, 20",
        "keywords": "заява скарга звернення зразок написати держорган відповідь строк 30 днів",
        "summary": (
            "У заяві чи скарзі необхідно вказати ПІБ, місце проживання, суть порушеного питання, прохання або вимогу, "
            "дату та підпис. Загальний строк розгляду звернення становить не більше 1 місяця (до 45 днів у складних випадках)."
        ),
        "steps": [
            "Сформулюйте шапку: кому (орган/підприємство) і від кого (ПІБ, контакти).",
            "Коротко й без емоцій опишіть факти: дати, суми, імена, посилання на чеки чи договори.",
            "Чітко сформулюйте вимогу в пункті «ПРОШУ:».",
            "Додайте перелік копій додатків, поставте дату та підпис.",
        ],
    },
]

RISK_PATTERNS = [
    (r"штраф|пен[яі]|неустойк", "Високий", "Знайдено згадку про штрафи, пеню або неустойку — перевірте розмір і умови нарахування."),
    (r"автоматичн\w+\s+пролонгац|автопролонгац", "Середній", "Можлива автопролонгація договору — перевірте, за скільки днів потрібно попередити про відмову."),
    (r"односторонн\w+\s+порядк", "Високий", "Можливість односторонньої зміни умов або розірвання договору — ризик невигідних змін."),
    (r"без\s+поверненн|не\s+повертаєтьс", "Високий", "Умова про неповернення коштів або депозиту — перевірте правомірність."),
    (r"конфіденційн|нерозголошенн|nda", "Середній", "Умови конфіденційності (NDA) — перевірте строк дії та відповідальність за порушення."),
    (r"форс-мажор|непереборн\w+\s+сил", "Низький", "Є положення про форс-мажор — перевірте, як саме сторона має підтверджувати обставини."),
    (r"передач\w+\s+прав|виключн\w+\s+майнов", "Високий", "Пункт про передачу майнових/авторських прав — уточніть обсяг прав і момент переходу."),
]


def mask_personal_data(text: str) -> str:
    """Базова анонімізація перед відправкою у зовнішній API (GDPR / безпека)."""
    text = re.sub(r"\b\d{10}\b", "[РНОКПП_ПРИХОВАНО]", text)
    text = re.sub(r"\+?380\d{9}\b|\b0\d{9}\b", "[ТЕЛЕФОН_ПРИХОВАНО]", text)
    text = re.sub(r"[\w\.-]+@[\w\.-]+\.\w+", "[EMAIL_ПРИХОВАНО]", text)
    return text


def extract_text_from_file(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    if name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".docx"):
        doc = Document(uploaded_file)
        return "\n".join(p.text for p in doc.paragraphs)
    return ""


def retrieve_laws(query: str, top_k: int = 2) -> list[dict]:
    corpus = [f"{item['category']} {item['keywords']} {item['summary']}" for item in LAW_DB]
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(corpus + [query])
    scores = cosine_similarity(tfidf[-1], tfidf[:-1]).flatten()
    best_idx = scores.argsort()[::-1][:top_k]
    results = []
    for idx in best_idx:
        if scores[idx] > 0.01:
            rec = LAW_DB[idx].copy()
            rec["score"] = round(float(scores[idx]), 3)
            results.append(rec)
    if not results:
        rec = LAW_DB[0].copy()
        rec["score"] = 0.0
        results.append(rec)
    return results


def analyze_document_risks(text: str) -> list[dict]:
    findings = []
    for pattern, level, comment in RISK_PATTERNS:
        matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
        if matches:
            snippet = text[max(0, matches[0].start() - 40) : min(len(text), matches[0].end() + 80)].replace("\n", " ")
            findings.append({"Рівень ризику": level, "Коментар": comment, "Фрагмент": f"...{snippet}..."})
    return findings


def generate_llm_answer(provider: str, api_key: str, query: str, laws: list[dict], doc_text: str) -> str:
    safe_query = mask_personal_data(query)
    safe_doc = mask_personal_data(doc_text[:4000]) if doc_text else ""
    context = "\n".join([f"- {l['source']}: {l['summary']}" for l in laws])
    prompt = (
        "Ти — LegalMind AI, інформаційний юридичний помічник з права України.\n"
        "Відповідай простою українською мовою, структуровано (короткий висновок, правові підстави, покроковий план).\n"
        "НЕ вигадуй неіснуючі статті законів; спирайся на наданий контекст. Наприкінці нагадай, що це не є офіційною консультацією адвоката.\n\n"
        f"Контекст норм:\n{context}\n\n"
        f"Запит користувача: {safe_query}\n"
        + (f"\nФрагмент документа:\n{safe_doc}\n" if safe_doc else "")
    )
    if provider == "OpenAI":
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return resp.choices[0].message.content
    if provider == "Google Gemini":
        from google import genai
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return resp.text
    return ""


def generate_complaint_template(who: str, from_person: str, issue: str, demand: str) -> str:
    return f"""Кому: {who}
Від кого: {from_person}

ЗАЯВА / ПРЕТЕНЗІЯ

Я, {from_person}, звертаюся у зв'язку з наступною ситуацією:
{issue}

Відповідно до чинного законодавства України прошу:
{demand}

Про результати розгляду прошу повідомити мене у встановлений законом строк.

Додатки: копії підтвердних документів (чеки / договір / листування).

Дата: «___» __________ 2026 р.                Підпис: ____________
"""


def main():
    st.title("⚖️ LegalMind AI")
    st.caption("MVP персонального юридичного помічника (RAG-пошук законодавства України + аналіз договорів)")

    st.warning(
        "⚠️ **Дисклеймер:** LegalMind AI є інформаційно-довідковим сервісом і **не замінює ліцензованого адвоката**. "
        "У складних або судових спорах зверніться до кваліфікованого юриста."
    )

    with st.sidebar:
        st.header("🤖 Налаштування AI")
        mode = st.radio(
            "Режим роботи",
            ["Локальний RAG (без API-ключа)", "OpenAI", "Google Gemini"],
            index=0,
        )
        api_key = ""
        if mode != "Локальний RAG (без API-ключа)":
            api_key = st.text_input(f"API-ключ {mode}", type="password")
            st.caption("Персональні дані (РНОКПП, телефони, email) автоматично маскуються перед відправкою в API.")

        st.markdown("---")
        st.markdown("**База знань у MVP:**")
        for item in LAW_DB:
            st.markdown(f"- {item['category']}")

    tab1, tab2, tab3 = st.tabs(["💬 Юридична консультація", "📄 Аналіз документа", "📝 Генератор заяви"])

    with tab1:
        st.subheader("Опишіть вашу ситуацію звичайною мовою")
        examples = [
            "",
            "Мені не повертають гроші за товар з браком. Що робити?",
            "Чи може роботодавець звільнити мене без попередження?",
            "Які документи потрібні для оформлення спадщини?",
        ]
        chosen = st.selectbox("Або оберіть типове питання:", examples)
        query = st.text_area("Ваше запитання:", value=chosen, height=100)

        if st.button("🔍 Отримати відповідь", type="primary"):
            if not query.strip():
                st.error("Введіть юридичне запитання.")
            else:
                laws = retrieve_laws(query, top_k=2)
                if mode != "Локальний RAG (без API-ключа)" and api_key:
                    with st.spinner("Генеруємо відповідь через LLM API..."):
                        try:
                            ans = generate_llm_answer(mode, api_key, query, laws, "")
                            st.markdown("### Відповідь LegalMind AI")
                            st.write(ans)
                        except Exception as e:
                            st.error(f"Помилка API: {e}")
                else:
                    top = laws[0]
                    st.markdown(f"### Категорія: {top['category']}")
                    st.info(top["summary"])
                    st.markdown("**Покрокові дії:**")
                    for i, step in enumerate(top["steps"], 1):
                        st.markdown(f"{i}. {step}")

                st.markdown("### 📚 Релевантні джерела (законодавство України)")
                for l in laws:
                    st.markdown(f"- **{l['source']}** *(релевантність: {l['score']})*")

    with tab2:
        st.subheader("Завантажте договір або заяву (.txt, .pdf, .docx)")
        uploaded = st.file_uploader("Оберіть файл для експрес-аудиту", type=["txt", "pdf", "docx"])
        doc_text = ""
        if uploaded is not None:
            try:
                doc_text = extract_text_from_file(uploaded)
            except Exception as e:
                st.error(f"Не вдалося прочитати файл: {e}")
        else:
            doc_text = st.text_area("Або вставте текст документа вручну:", height=150)

        if st.button("🧠 Проаналізувати ризики", type="primary"):
            if not doc_text.strip():
                st.error("Завантажте файл або вставте текст документа.")
            else:
                risks = analyze_document_risks(doc_text)
                if risks:
                    st.markdown("### Знайдені потенційні ризики")
                    st.dataframe(pd.DataFrame(risks), use_container_width=True, hide_index=True)
                else:
                    st.success("Явних критичних маркерів (штрафи, автопролонгація, одностороння зміна умов) не виявлено. Все одно уважно прочитайте фінансові умови.")

                if mode != "Локальний RAG (без API-ключа)" and api_key:
                    laws = retrieve_laws(doc_text[:500], top_k=2)
                    with st.spinner("Формуємо пояснення документа простою мовою..."):
                        try:
                            ans = generate_llm_answer(mode, api_key, "Поясни цей договір простими словами та виділи головні ризики.", laws, doc_text)
                            st.markdown("### AI-пояснення простою мовою")
                            st.write(ans)
                        except Exception as e:
                            st.error(f"Помилка API: {e}")

    with tab3:
        st.subheader("Швидкий шаблон заяви / претензії")
        who = st.text_input("Кому (назва магазину, компанії або держоргану):", placeholder="ТОВ «Назва»")
        from_person = st.text_input("Від кого (ПІБ, контакти):", placeholder="Іваненко Іван Іванович, тел. ...")
        issue = st.text_area("Коротко опишіть суть проблеми:", placeholder="12.12.2026 я придбав(ла) товар...")
        demand = st.text_area("Ваша вимога:", placeholder="Повернути сплачені кошти у сумі ... грн.")

        if st.button("📄 Згенерувати чернетку"):
            if not (who and from_person and issue and demand):
                st.error("Заповніть усі поля.")
            else:
                tpl = generate_complaint_template(who, from_person, issue, demand)
                st.text_area("Готова чернетка:", value=tpl, height=300)
                st.download_button(
                    label="💾 Завантажити як .txt",
                    data=tpl.encode("utf-8"),
                    file_name="zayava_legalmind.txt",
                    mime="text/plain",
                )


if __name__ == "__main__":
    main()
