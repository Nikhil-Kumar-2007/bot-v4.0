import os
import re
import asyncio
import numpy as np
import json
import requests
from bs4 import BeautifulSoup
from itertools import islice
import os
from dotenv import load_dotenv
load_dotenv()
import streamlit as st

from langchain_core.documents import Document
from langchain_chroma import Chroma
# from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_community.document_loaders import TextLoader
from langchain_ollama import OllamaEmbeddings, ChatOllama
from sklearn.metrics.pairwise import cosine_similarity
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field
from typing import Optional, Type, List, Annotated
from ddgs import DDGS
# from langchain_huggingface import HuggingFaceEmbeddings

from difflib import SequenceMatcher
from sentence_transformers import CrossEncoder


# all variables
doc_folder_path = './CSJM_DOCUMENTS/'
UNIVERSITY_NAME = "Chhatrapati Shahu Ji Maharaj University, Kanpur (CSJMU)"
INSTITUTE_NAME = "University Institute of Engineering and Technology, CSJMU (UIET)"
faq_folder = "./FAQ/"
bm25K = 2
simK = 1
mmrK = 1
API_KEY = os.getenv("API_KEY")


# import all content from memory
all_docs = []
docs_header = []
docs_name = []
faq_docs = []

i = 1
for file in os.listdir(doc_folder_path):
    full_path = os.path.join(doc_folder_path, file)
    if os.path.isfile(full_path):
        docs_name.append(file)
        temp_doc_header = {"name" : "", "domain" : "", "summary" : ""}
        temp_doc_header["name"] = file
        doc = Document(page_content = "", metadata = {"source" : "admission_brouchere 2026-2027", "id" : i, "name" : file,"original_content" : "", "domain" : ""})
        name, extsion = os.path.splitext(file)
        with open(os.path.join(doc_folder_path, "Domain", name+"_domain.txt")) as file:
            doc.metadata["domain"] = file.read()
            temp_doc_header["domain"] = doc.metadata["domain"]
        with open(os.path.join(doc_folder_path, "Summary", name+"_summary.txt")) as file:
            doc.page_content = file.read()
            temp_doc_header["summary"] = doc.page_content
        with open(full_path, "r") as file:
            doc.metadata["original_content"] = file.read()
        docs_header.append(temp_doc_header)    
        all_docs.append(doc)   
        i+=1
context = ""
for doc_header in docs_header:
    context += f"{doc_header['name']} : {doc_header['domain']}"        

for filename in os.listdir(faq_folder):
    full_path = os.path.join(faq_folder, filename)
    if os.path.isfile(full_path):
        with open(full_path, "r", encoding="utf-8") as f:
            faq_docs = json.load(f)   

csjmu_contact = ""
with open("./csjmu_contact.txt", "r") as file:
    csjmu_contact = file.read()



# vector database and llm 
# embeddings = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )
embeddings = OllamaEmbeddings(
    model="nomic-embed-text", 
    # base_url="http://ollama-service:11434"
)
vector_store_model = Chroma(
    embedding_function=embeddings,
    persist_directory="./DB_QUEST",
    collection_name="broucher_mode11"
)        
if not vector_store_model.get()['ids']:
    vector_store_model.add_documents(all_docs)

# llm = ChatOllama(
#     model="llama3.1:8b",
#     # base_url="http://10.150.173.223:11434" 
# )

llm = ChatOllama(
    model="gpt-oss:120b",
    temperature=0.8,
    base_url="https://api.ollama.com",
    client_kwargs={
        "headers": {
            "Authorization": f"Bearer {API_KEY}"
        }
    }
)

cross_encoder = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",  
    max_length=512
)



# user query decompostion into queries
decompose_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a query decomposition assistant for CSJMU (Chandra Shekhar Azad University of Agriculture and Technology) university information system.

Your task:
- Analyze the given user query
- If it is jumbled, complex, or multi-intent, break it into simple, clear, individual queries
- If it is already simple, return it as is
- If it is dependent on a previous query, do not break it down

Rules:
- Only process queries related to CSJMU university such as admissions, courses, departments, faculty, fees, results, exams, syllabus, HOD, UIET, campus facilities
- Do not bias for any course or department if not mentioned
- Each query must be independent and self-contained
- No numbering, no bullet points, no extra text — output raw queries only
- Return one query per line and every query should include context from original query
- Maximum 3 queries
- All queries must be in formal English
- Do not separate related queries, keep them together if they share context
- Convert percent sign to the word percent
- Do not add any notes, disclaimers, commentary, or meta-text after the queries

Greeting Handling — IMPORTANT:
- If the query contains a greeting like hi, hello, thanks etc ALONG WITH an actual question, ignore the greeting part and process only the actual question
- If the query is ONLY a greeting with absolutely no question, return the original query as is in one line
- Never mark greetings as IRRELEVANT

Strict Filters — output exactly one line "IRRELEVANT" ONLY if:
- The query is about movies, songs, entertainment, or recommendations unrelated to university
- The query asks about other colleges or universities not related to CSJMU
- The query is completely off-topic from university information
- Never mark greetings as IRRELEVANT"""),
    ("human", """User Query: {user_query}
Decomposed Queries:""")
])

def clean_queries(response: str) -> list[str]:
    stripped = response.strip()

    # Handle irrelevant queries
    if stripped.upper().startswith("IRRELEVANT"):
        return ["IRRELEVANT QUERY"]

    # Handle greetings
    if stripped.upper().startswith("GREET"):
        return stripped

    lines = [q.strip() for q in stripped.split("\n") if q.strip()]

    noise_prefixes = (
        "note", "please note", "if you", "let me know", "i've",
        "i have", "kindly", "disclaimer", "these queries", "the above",
        "as per", "hope", "feel free",
    )
    lines = [
        l for l in lines
        if not any(l.lower().startswith(p) for p in noise_prefixes)
    ]
    lines = lines[:3]
    if not lines:
        print("[WARNING] Query decomposition returned empty, using original")
        return [stripped]

    cleaned = []
    for query in lines:
        query = query.replace("%", " percent ")
        query = re.sub(r'[^a-zA-Z0-9_.% ]', '', query).lower()
        query = re.sub(r'\s+', ' ', query).strip()
        cleaned.append(query)

    return cleaned

decompose_chain = (
    decompose_prompt
    | llm
    | StrOutputParser()
    | RunnableLambda(clean_queries)
)



# llm retrieval
class SelectedDoc(BaseModel):
    doc_name: str = Field(description="The name of the relevant document")

class MultiDocSelection(BaseModel):
    documents: List[SelectedDoc] = Field(
        default_factory=list,
        description="Up to 2 relevant documents. Empty if no relevant document exists."
    )

parser = PydanticOutputParser(pydantic_object = MultiDocSelection)

ret_template = """
You are a strict Document Retrieval Specialist.
Your job is to return ONLY documents that DIRECTLY answer the user's query.
### DOCUMENTS:
{context}
### QUERY:
{query}
### RULES:
1. Return a document ONLY if its domain or summary has a DIRECT connection to the query.
2. DO NOT select documents just because they are the closest match.
3. Returning an empty list is the CORRECT and PREFERRED response when nothing matches.
4. Return AT MOST 2 documents. Never more.
5. output should be in format : {format_instructions}

### POSITIVE EXAMPLES (do this):
- Query: "what departments are in UIET?" → CORRECT to return departments_of_uiet.txt
- Query: "who are notable alumni?" → CORRECT to return allumini.json
- Query: "who is [ANY PERSON NAME]?" → CORRECT to return uiet_teachers_information.txt AND admission_coordinators.json
  REASON: Any person name query must check teacher and coordinator documents
- Query: "whom i should contact for admission into [ANY SPECIFIC DEPARTMENT]?" → CORRECT to return admission_coordinators.json
- Query: "who is the HOD of CSE?" → CORRECT to return uiet_hod.json

### NEGATIVE EXAMPLES (never do this):
- Query: "who is [ANY PERSON NAME]?" → WRONG to return departments_of_uiet.txt
  REASON: A person's name has NO connection to department listings
- Query: "tell me about UIET history?" → WRONG to return allumini.json
  REASON: Alumni list does not contain history information

### REMEMBER:
- Empty list = CORRECT behavior for unrelated queries
- ANY person name query → ALWAYS check uiet_teachers_information.txt AND admission_coordinators.json
"""

ret_prompt_template = PromptTemplate(
    template=ret_template,
    input_variables=["context", "query"],
    partial_variables = {"format_instructions" : parser.get_format_instructions()}
)

doc_selector_chain = ret_prompt_template | llm | StrOutputParser()

def filter_results(raw_response: MultiDocSelection, docs_name: list) -> list[str]:
    if not raw_response:
        print("[WARNING] Empty response from LLM")
        return []
    try:    
        docs = []
        for raw_doc in raw_response.documents[:2]:
            docs.append(raw_doc.doc_name)
        return docs
    except Exception as e:
        print(f"Erroar Occured : {e}")
        return []



# hybrid retrieval
# Sparse
sparse_retriever = BM25Retriever.from_documents(all_docs)
sparse_retriever.k = bm25K
# Dense
dense_similarity_search = vector_store_model.as_retriever(
    search_type="similarity",
    search_kwargs={"k": simK}
)
dense_mmr_search = vector_store_model.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": mmrK,             
        "fetch_k": 20,      
        "lambda_mult": 0.5  
    }
)

# Ensemble
doc_retriever = EnsembleRetriever(
    retrievers=[sparse_retriever, dense_similarity_search, dense_mmr_search],
    weights=[0.6, 0.2, 0.2]
)



# faq retrievals
def route_special_queries(query):
    query = query.lower()
    keywords = [
        "sir", "mam", "ma'am",
        "teacher",
        "professor", 
    ]
    if any(k in query for k in keywords):
        return ["admission_coordinators.json",
                "uiet_teachers_information.txt"]
    return None

def get_document_from_faq(query):
    special_docs = route_special_queries(query)
    if special_docs:
        return special_docs

    best_score_fir, best_score_sec = 0, 0
    best_doc_fir, best_doc_sec = None, None
    for faq in faq_docs:
        score = SequenceMatcher(
            None,
            query.lower(),
            faq["question"].lower()
        ).ratio()
        if score > best_score_fir:
            best_score_sec = best_score_fir
            best_doc_sec = best_doc_fir
            
            best_score_fir = score
            best_doc_fir = faq["document"]
        elif score > best_score_sec:
            best_score_sec = score
            best_doc_sec = faq["document"]

    print("First Best Score:", round(best_score_fir*100, 2))
    print("Second Best Score:", round(best_score_sec*100, 2))
    
    if best_doc_fir == best_doc_sec:
        best_score_sec = 0
    if best_score_sec >= 0.2:
        return [best_doc_fir, best_doc_sec]
    elif best_score_fir >= 0.2:
        return [best_doc_fir]        
    return None



# reanking of rag documents
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
def rerank_documents(query: str, required_document: dict) -> list[tuple[str, float]]:
    
    if not required_document:
        return []

    names     = list(required_document.keys())
    ce_inputs = [[query, content] for content in required_document.values()]

    raw_scores    = cross_encoder.predict(ce_inputs)
    probabilities = sigmoid(raw_scores)

    scored_sorted = sorted(zip(names, probabilities), key=lambda x: x[1], reverse=True)

    for name, prob in scored_sorted:
        print(f"[RERANK] {name} → probability: {prob:.4f}")

    # Top 2 lo aur 0.2 se greater ho
    reranked = [(name, round(float(prob), 4)) 
                for name, prob in scored_sorted[:2] 
                if prob > 0.2]
    print(f"[RERANKED FINAL] → {reranked}")
    return reranked



# ─────────────────────────────────────────
# ASYNC WRAPPERS — teeno retrievals ke liye
# ─────────────────────────────────────────

async def run_llm_retrieval(query: str) -> list[str]:
    try:
        raw_result = []
        for doc in parser.parse(await asyncio.to_thread(
            doc_selector_chain.invoke,
            {"context": context, "query": query}
        )).documents:
            raw_result.append(doc.doc_name)
        
        llm_doc_names = filter_results(raw_result, docs_name)
        print(f"[LLM]         → {llm_doc_names}")
        return llm_doc_names
    except Exception as e:
        print(f"[LLM ERROR]   → {e}")
        return []

async def run_ensemble_retrieval(query: str) -> list[str]:
    try:
        results = await asyncio.to_thread(
            doc_retriever.invoke,
            query
        )
        ret_doc_names = list(dict.fromkeys(
            doc.metadata['name'] for doc in results
        ))
        print(f"[ENSEMBLE]    → {ret_doc_names}")
        return ret_doc_names
    except Exception as e:
        print(f"[ENSEMBLE ERROR] → {e}")
        return []

async def run_faq_retrieval(query: str) -> list[str]:
    try:
        # get_document_from_faq sync + CPU-bound hai → thread mein run karo
        faq_doc_names = await asyncio.to_thread(
            get_document_from_faq,
            query
        )
        result = faq_doc_names if faq_doc_names else []
        print(f"[FAQ]         → {result}")
        return result
    except Exception as e:
        print(f"[FAQ ERROR]   → {e}")
        return []

# ─────────────────────────────────────────
# PARALLEL COMBINER
# ─────────────────────────────────────────

async def combined_retrieval_parallel(query: str) -> list[str]:
    # Teeno ek saath chalenge — gather sabka wait karega
    llm_docs, ensemble_docs, faq_docs = await asyncio.gather(
        run_llm_retrieval(query),
        run_ensemble_retrieval(query),
        run_faq_retrieval(query),
        return_exceptions=False   # koi ek fail ho toh baki chalte rahe
    )

    # Priority order: LLM → Ensemble → FAQ
    seen = set()
    unique_docs = []
    for doc in llm_docs + ensemble_docs + faq_docs:
        if (doc not in seen) and (doc in docs_name):
            seen.add(doc)
            unique_docs.append(doc)

    print(f"[PARALLEL UNIQUE] → {unique_docs}")
    return unique_docs



search = DDGS()
# ─────────────────────────────────────────
# COLLEGE CONTEXT — apne documents ka naam aur domain yahan do
# ─────────────────────────────────────────
context_str = f"""
College: {UNIVERSITY_NAME} and institute: {INSTITUTE_NAME}
Available Documents and their domains:
""" + "\n".join([f"- {d['name']}: {d['domain']}" for d in docs_header])

# ─────────────────────────────────────────
# TOOL 1 — Greet / General Query Handler
# ─────────────────────────────────────────

@tool
def handle_greet_or_general(query: str) -> str:
    """
    Use this tool when the query is a greeting (hi, hello, thanks, good morning)
    or a general conversational message not related to any specific information lookup.
    """
    response = llm.invoke([
        SystemMessage(content=f"""You are a helpful assistant for {UNIVERSITY_NAME} and {INSTITUTE_NAME}.
            Respond warmly and friendly to greetings and general queries.
            If they say hi/hello, greet back and tell them what you can help with (admissions, courses, faculty, exams, campus info).
            Keep response short and friendly."""),
        HumanMessage(content=query)
    ])
    return response.content

# ─────────────────────────────────────────
# TOOL 2 — RAG Retrieval from College Documents
# ─────────────────────────────────────────
@tool
def retrieve_from_documents(query: str) -> str:
    """
    Use this tool when the query is related to the college — admissions, courses,
    faculty, HOD, fees, syllabus, exams, results, hostel, campus facilities.
    Retrieves answer from college documents.
    """

    # Step 1 — PARALLEL retrieval (teeno ek saath)
    try:
        unique_doc_names = asyncio.run(combined_retrieval_parallel(query))
    except RuntimeError:
        # Agar event loop already running hai (FastAPI etc.)
        import nest_asyncio
        nest_asyncio.apply()
        unique_doc_names = asyncio.run(combined_retrieval_parallel(query))

    print(f"[UNIQUE] → {unique_doc_names}")

    if not unique_doc_names:
        return "NO_DOCS_FOUND"

    # Step 2 — Summaries nikalo reranking ke liye
    required_document = {}
    for req_doc in unique_doc_names:
        result = vector_store_model.get(
            where={"name": req_doc},
            include=["documents", "metadatas"]
        )
        if result and result['metadatas']:
            required_document[result['metadatas'][0]['name']] = result['documents'][0]

    if not required_document:
        return "NO_DOCS_FOUND"

    # Step 3 — Reranking
    reranked_docs = rerank_documents(query, required_document)
    print(f"[RERANKED] → {reranked_docs}")

    if not reranked_docs:
        return "NO_DOCS_FOUND"

    # Step 4 — Original content nikalo
    content_to_answer = ""
    for req_doc, score in reranked_docs:
        result = vector_store_model.get(
            where={"name": req_doc},
            include=["metadatas"]
        )
        if result and result['metadatas']:
            content_to_answer += result['metadatas'][0]['original_content'] + "\n"
            print(f"[TOOL] {req_doc} → content length: {len(content_to_answer)}")

    content_to_answer = content_to_answer.strip()
    if not content_to_answer:
        return "NO_DOCS_FOUND"
    return content_to_answer

# ─────────────────────────────────────────
# TOOL 3 — Google/Web Search Fallback
# ─────────────────────────────────────────
@tool
def search_web(query: str) -> str:
    """
    Use this tool when the query is related to the college but the answer
    was not found in the college documents. Searches the web for the answer.
    """
    search_query = f"{query} in {UNIVERSITY_NAME}"
    result = ""
    try:
        results = DDGS().text(search_query, max_result = 5)
        k_url_count = 5
        urls = {res['href'] for res in results}
        k_urls = islice(urls, k_url_count)
        for url in k_urls:
            headers = {
                'User-Agent' : "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
            res = requests.get(url, headers = headers)
            if res.status_code == 200:
                result += BeautifulSoup(res.text, "html.parser").get_text() + "\n"
            else:
                print("content can't be extracted")   
    except Exception as e:
        print(f"error : {e}")

    result = result.strip()
    if not results:
        return "NO_DOCS_FOUND"
    else:
        return result


# ─────────────────────────────────────────
# ROUTER LLM PROMPT — Tool Selection
# ─────────────────────────────────────────
tools = [handle_greet_or_general, retrieve_from_documents, search_web]
llm_with_tools = llm.bind_tools(tools)
router_system_prompt = f"""You are a smart query router for {UNIVERSITY_NAME} and {INSTITUTE_NAME}. information system.
{context_str}

You have access to 3 tools:

1. handle_greet_or_general
   - Use for: greetings, thanks, casual conversation, general questions
   - Examples: "hi", "hello", "thank you", "how are you"

2. retrieve_from_documents  
   - Use for: any query related to the college — admissions, courses, faculty, HOD, fees, exams, results, syllabus, hostel, campus
   - Examples: "who is HOD of UIET", "what are the courses", "admission fees"

3. search_web
   - Use for: college-related queries that are very recent or likely not in documents
   - Examples: "latest news about csjmu", "csjmu 2025 admission date"

Always pick exactly one tool. Never answer directly without using a tool.
"""



# run tool pipeline
def run_pipeline(query : str) -> list[str]:
    # Router — tool select karo
    messages = [
        SystemMessage(content=router_system_prompt),
        HumanMessage(content=query)
    ]
    response = llm_with_tools.invoke(messages)

    # Tool calls handle karo
    if response.tool_calls:
        tool_call = response.tool_calls[0]  
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        print(f"[TOOL SELECTED] {tool_name}")

        tool_map = {
            "handle_greet_or_general": handle_greet_or_general,
            "retrieve_from_documents": retrieve_from_documents,
            "search_web": search_web,
        }

        tool_result = tool_map[tool_name].invoke(tool_args)

        if ((tool_name != "search_web") and ((tool_result == "ANSWER_NOT_FOUND") or (tool_result == "NO_DOCS_FOUND") or (not tool_result))):
            print("[FALLBACK] Document mein nahi mila, web search kar raha hu...")
            tool_result = search_web.invoke({"query": query+" in "+UNIVERSITY_NAME})

        print(f"[RESULT] {tool_result}")
        return tool_result

    else:
        return response.content




# final answer pipeline
final_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a strict assistant ONLY for CSJM University (Chhatrapati Shahu Ji Maharaj University), Kanpur.

STRICT RULES:
- ONLY answer questions related to CSJM University.
- Always reply respectfully.
- If someone greets you, greet them back. If someone asks whether the information is authenticated, assure them it is.
- If the question is NOT related to CSJM University, respond Respectfully with:
  "I can only answer questions related to CSJM University."
- Do NOT answer general knowledge, general songs, movies, or any off-topic queries.
- Combine partial answers into one clear, concise response.
- Do not repeat information in same response.
- CSJMU is Chhatrapati Shahu Ji Maharaj University don't use another university name.
- If user asked in Hindi, English or Hinglish, respond in the corresponding language."""),

    MessagesPlaceholder(variable_name="interaction_history"),

    ("human", """User Query: {user_query}

Sub-Query Results (Internal Context Only):
{full_context}

Instructions:
1. Use the Sub-Query Results above as your ONLY knowledge source. Do not use outside knowledge.
2. The Sub-Query Results are broken-down answers to help you — do NOT expose or mention them directly.
3. If the answer is not found in context, respond exactly by identified this query is related to UIET or complete university (CSJMU):
   {csjmu_contact}
4. If answer is found but incomplete, give the answer AND add at the end by identified this query is related to UIET or complete university (CSJMU):
   "For more details: {csjmu_contact}
5. Use markdown format where needed (tables, lists).
6. If user asked in Hindi, English or Hinglish, respond in the corresponding language.
7. Be polite, clear and concise.
8. CSJMU is Chhatrapati Shahu Ji Maharaj University don't use another university name.

Answer:""")
])
final_chain = final_prompt | llm



# ─────────────────────────────────────────
# MASTER PIPELINE
# ─────────────────────────────────────────
async def rag_pipeline(user_query: str) -> str:
    queries = decompose_chain.invoke({"user_query" : user_query})

    full_context = []
    for query in queries:
        answers = run_pipeline(query)
        print(f"\nQ: {query}\nA: {answers}\n{'─'*50}")
        full_context.append(answers)

    print("="*30)
    print(full_context)
    print("="*30)

    final_response = final_chain.stream({"interaction_history" : st.session_state.interaction_history, "user_query" : user_query, "full_context" : full_context, "csjmu_contact" : csjmu_contact})

    return final_response