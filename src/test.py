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
from GraphRAG import GraphRAG
from GraphRAG_OpenAI_Extractor import OpenAIExtractor
from LLM_RAG_integration import OpenAIChatGPTLLM, RAGAnswerer, RAGConfig
from LLM_GraphRAG_integration import GraphRAGAnswerer, GraphRAGConfig
from HybridRAG import HybridRAGAnswerer, HybridRAGConfig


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



# vector_chunks = chunk_documents(prepared_docs, chunk_size_chars=4000, overlap_chars = 400, min_chunk_chars = 300)
# graph_chunks = chunk_documents(prepared_docs, chunk_size_chars=5000, overlap_chars = 0, min_chunk_chars = 300)

# for chunk in graph_chunks:
#     print("chunk_id: ", chunk.chunk_id)
#     print("doc_id: ", chunk.doc_id)
#     print("char_start: ", chunk.char_start)
#     print("char_end: ", chunk.char_end)
#     print("page_start: ", chunk.page_start)
#     print("page_end: ", chunk.page_end)
#     print("metadata: ", chunk.metadata)
#     print("text: ", chunk.text)
#     print("\n\n\n-------------------------\n-------------------------\n-------------------------\n\n\n")
    

#############################################
# Tworzenie bazy wektorowej i jej odpytanie #
#############################################
store = NpzVectorStore("vector_store")
embedder = SentenceTransformersEmbedder(model_name="BAAI/bge-base-en-v1.5")  # or "all-MiniLM-L6-v2"
rag = VectorRAG(embedder=embedder, store=store)

# zapis do plików na dysku
# rag.index_chunks(vector_chunks)

# wyszukanie - top_k zwraca top 5 najlepiej pasujących chunków
results = rag.retrieve("How Do Massive Black Holes Form?", top_k=5)
# results = rag.retrieve("Things that dark matter cannot be?", top_k=5)
for r in results:
    print(f"{r.score:.3f} {r.chunk.chunk_id} pages={r.chunk.page_start}-{r.chunk.page_end}")




###########################################
# Tworzenie bazy grafowej i jej odpytanie #
###########################################
extractor = OpenAIExtractor(
    model="gpt-5-mini",
    #temperature=0.0,
    min_relation_confidence=0.0,
    min_quote_chars=10,
    drop_generic_entities=True,
)

graphrag = GraphRAG(
    graph_dir="graph_store",
    extractor=extractor,
)

# Build / extend graph incrementally
# graphrag.ingest_chunks(graph_chunks, save=True)

# Quick exploration:
eid = graphrag.find_entity("squarks")
if eid:
    facts = graphrag.neighbors_facts(eid, hops=2)
    for f in facts:
        print(f"{f['src_name']} -[{f['rel_type']}]-> {f['dst_name']}")




##################################
# testy grafu                    #
##################################
# print("Ilość wezlow: ", graphrag.graph.number_of_nodes())
# print("Ilość krawedzi: ", graphrag.graph.number_of_edges())

import json

def dump_nodes(g, limit=None):
    for i, (nid, attrs) in enumerate(g.nodes(data=True), start=1):
        print(f"\n[{i}] node_id={nid}")
        print(json.dumps(attrs, ensure_ascii=False, indent=2))
        if limit and i >= limit:
            break


def dump_edges(g, limit=None):
    for i, (u, v, k, attrs) in enumerate(g.edges(keys=True, data=True), start=1):
        print(f"\n[{i}] {u} -[{attrs.get('rel_type', '?')}|key={k}]-> {v}")
        print(json.dumps(attrs, ensure_ascii=False, indent=2))
        if limit and i >= limit:
            break

# TODO odkomentować to co do weryfikacji
# dump_edges(graphrag.graph, limit=None)
# dump_nodes(graphrag.graph, limit=None) 

# TODO pozwala sprawdzic czy dana fraza jest w ogóle w grafie
# target = "black hole"
# for nid, attrs in graphrag.graph.nodes(data=True):
#     if attrs.get("canonical_name", "").lower() == target:
#         print("FOUND:", nid, attrs)
#         print("degree:", graphrag.graph.degree(nid))
#         print("out_edges:", list(graphrag.graph.out_edges(nid, keys=True))[:10])
#         print("in_edges:", list(graphrag.graph.in_edges(nid, keys=True))[:10])
#         break
# else:
#     print("Nie ma węzła canonical_name == 'squarks'")







########################################################################
# Docelowe odpytanie chatagPT wraz z dostarczonym przez nas kontekstem z VectorRAG #
########################################################################
# llm = OpenAIChatGPTLLM(model="gpt-5-mini")

# answerer = RAGAnswerer(
#     rag=rag,
#     llm=llm,
#     config=RAGConfig(
#         top_k=5,
#         min_score=0.55,
#         max_context_chars=12_000,
#         include_sources=True,
#     ),
# )

# out = answerer.answer("How Do Massive Black Holes Form?")
# print(out["answer"])
# print("Sources:", out["sources"])
# print("VectorRAG data: ", out["retrieved"])





########################################################################
# Docelowe odpytanie chatagPT wraz z dostarczonym przez nas kontekstem z GraphRAG #
########################################################################
# llm = OpenAIChatGPTLLM(model="gpt-5-mini")

# graph_answerer = GraphRAGAnswerer(
#     graphrag=graphrag,
#     llm=llm,
#     config=GraphRAGConfig(
#         hops=2,
#         max_facts=30,
#         min_confidence=0.5,
#         max_context_chars=12_000,
#         include_sources=True,
#     ),
# )

# out = graph_answerer.answer(
#     question="What can we infer about squarks and their signatures at colliders?",
#     seed_entity=None,   # ważne: GraphRAG startuje od encji
# )

# print(out["answer"])
# print("Sources:", out["sources"])





########################################################################
# Docelowe odpytanie chatagPT wraz z dostarczonym przez nas kontekstem z HybridRAG #
########################################################################
llm = OpenAIChatGPTLLM(model="gpt-5-mini")

hybrid = HybridRAGAnswerer(
    rag=rag,
    graphrag=graphrag,
    llm=llm,
    config=HybridRAGConfig(
        top_k=5,
        min_score=0.50,
        hops=2,
        max_facts=30,
        min_confidence=0.5,
        max_context_chars=12_000,
        include_sources=True,
        max_seeds=3,
    ),
)

out = hybrid.answer("What can we infer about squarks and their signatures at colliders?")
print(out["answer"])
print("Seeds:", out["seed_entities"])
print("Sources:", out["sources"][:5])