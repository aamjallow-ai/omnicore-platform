#!/usr/bin/env python3

import sys
import os
sys.path.append('D:\\OmniCore\\admin_platform')

from search_infra import SearchEngine

def search_football_data():
    """Search for football-related data using OmniCore SearchEngine"""
    try:
        se = SearchEngine()
        se.ensure_index('D:\\')
        
        # Search for football-related terms
        search_terms = 'football soccer fixture prediction match'
        results = se.search(search_terms, 'D:\\')
        
        print(f"Found {len(results)} football-related results:")
        
        # Show top 20 results
        for i, result in enumerate(results[:20]):
            print(f"{i+1}. {result.path} (score: {result.score:.2f})")
            
        return results
        
    except Exception as e:
        print(f"Error searching football data: {e}")
        return []

if __name__ == "__main__":
    results = search_football_data()