from search_infra import SearchEngine

print("Initializing SearchEngine...")
engine = SearchEngine()
print("Starting Indexing of D:/ ...")
success = engine.ensure_index("D:/")
if success:
    print("Indexing COMPLETE.")
else:
    print("Indexing FAILED.")
