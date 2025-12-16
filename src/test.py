# from openai import OpenAI
# client = OpenAI()

# response = client.responses.create(
#     model="gpt-5-mini",
#     input="Czy ciemna materia istnieje? Odpowiedz jednym krótkim zdaniem."
# )

# print(response.output_text)

from load_json import load_prepared_documents_from_file, PreparedDocument, Document
from chunker import chunk_documents
from VectorRAG import NpzVectorStore, SentenceTransformersEmbedder, VectorRAG
from LLM_RAG_integration import OpenAIChatGPTLLM, RAGAnswerer, RAGConfig

path = "../data/data.json"
prepared_docs = load_prepared_documents_from_file(path)
for document_data in prepared_docs:
    document = document_data.doc
    if document.doc_id == "eng_nlp_1.pdf":
        with open("../data/text1.txt", "r") as file:
            document_data.clean_text = file.read()
    
    if document.doc_id == "eng_nlp_2.pdf":
        with open("../data/text2.txt", "r") as file:
            document_data.clean_text = file.read()



# for document_data in prepared_docs:
#     document = document_data.doc
#     print("doc_id: ", document.doc_id)
#     print("source_path: ", document.source_path)
#     print("metadata: ", document.metadata)
    
#     print("page_map: ", document_data.page_map)
#     print("stats: \n")
#     for key, value in document_data.stats.items():
#         print(f"{key} - {value}")
    
#     print("\ntext: ", document_data.clean_text)

# class Chunk:
#     chunk_id: str
#     doc_id: str
#     text: str
#     char_start: int
#     char_end: int
#     page_start: Optional[int]
#     page_end: Optional[int]
#     metadata: Dict[str, str]



chunks = chunk_documents(prepared_docs, chunk_size_chars=4000, overlap_chars = 400, min_chunk_chars = 300)

# for chunk in chunks:
#     print("chunk_id: ", chunk.chunk_id)
#     print("doc_id: ", chunk.doc_id)
#     print("char_start: ", chunk.char_start)
#     print("char_end: ", chunk.char_end)
#     print("page_start: ", chunk.page_start)
#     print("page_end: ", chunk.page_end)
#     print("metadata: ", chunk.metadata)
#     print("text: ", chunk.text)
#     print("\n\n\n-------------------------\n-------------------------\n-------------------------\n\n\n")
    

store = NpzVectorStore("vector_store")
embedder = SentenceTransformersEmbedder(model_name="BAAI/bge-base-en-v1.5")  # or "all-MiniLM-L6-v2"
rag = VectorRAG(embedder=embedder, store=store)

# zapis do plików na dysku
# rag.index_chunks(chunks)

# wyszukanie - top_k zwraca top 5 najlepiej pasujących chunków
results = rag.retrieve("How Do Massive Black Holes Form?", top_k=5)
# results = rag.retrieve("Things that dark matter cannot be?", top_k=5)
for r in results:
    print(f"{r.score:.3f} {r.chunk.chunk_id} pages={r.chunk.page_start}-{r.chunk.page_end}")





llm = OpenAIChatGPTLLM(model="gpt-5.2")

answerer = RAGAnswerer(
    rag=rag,
    llm=llm,
    config=RAGConfig(
        top_k=5,
        min_score=0.55,
        max_context_chars=12_000,
        include_sources=True,
    ),
)

out = answerer.answer("How Do Massive Black Holes Form?")
print(out["answer"])
print("Sources:", out["sources"])
print("VectorRAG data: ", out["retrieved"])