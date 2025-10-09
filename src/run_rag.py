import simple_rag as rag

# See which collections we’ll manage (must exist under ./data)
print(rag.list_collections())  
# -> ['agent', 'foundation_model', 'prompt_engineering', 'rai']  (if present)

# Build all collections
rag.build_index()  # or rag.rebuild_index()

# Or build just one
rag.build_index(collection="agent")

# Query a specific collection
res = rag.query("What are the refund terms?", collection="foundation_model", k=5)
print(res["response"])
print(res["sources"])
