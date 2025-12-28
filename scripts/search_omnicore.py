import json
import sys
import os

def search_index(query, index_path=r"D:\OmniCore\build\omnicore_search_index.json"):
    print(f"Searching OmniCore Index for: {query}")
    if not os.path.exists(index_path):
        print(f"Index not found at {index_path}")
        return

    try:
        with open(index_path, 'r') as f:
            index = json.load(f)
        
        # Correctly handle the index structure
        files_list = index.get('files', [])
        
        results = []
        for file_entry in files_list:
            # file_entry is a dict like {"n": "name", "p": "full_path", ...}
            path = file_entry.get('p', '')
            if query.lower() in path.lower():
                results.append(path)
        
        print(f"Found {len(results)} matches:")
        for r in results[:10]:
            print(f"  - {r}")
        if len(results) > 10:
            print(f"  ... and {len(results)-10} more")
            
    except Exception as e:
        print(f"Error searching index: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        search_index(sys.argv[1])
    else:
        print("Usage: python search_omnicore.py <query>")
