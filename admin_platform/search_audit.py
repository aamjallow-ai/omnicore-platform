#!/usr/bin/env python3
"""
Exhaustive Drive Search and Audit Script
Performs comprehensive searches across all drives for codebase files
"""

import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from search_infra import SearchEngine

def comprehensive_drive_search():
    """Perform exhaustive search across all drives"""
    print("🔍 Initializing OmniCore Search Engine...")
    se = SearchEngine()
    
    print(f"✅ SearchEngine initialized with {len(se.index)} indexed entries")
    print(f"📁 Index path: {se.get_index_path()}")
    
    # Key search patterns for codebase discovery
    patterns = [
        'elite', 'omnicore', 'cognidesk', 'footballai', 'dashboard',
        'coba', 'cord', 'codebas', 'admin', 'backup', 'build',
        'python', 'javascript', 'typescript', 'react', 'vue',
        'api', 'service', 'controller', 'model', 'view',
        'config', 'settings', 'utils', 'helpers', 'tools'
    ]
    
    print("\n🚀 Starting comprehensive drive search...")
    
    # Search D: drive
    print("\n📍 Searching D:\ drive...")
    d_results = {}
    for pattern in patterns:
        try:
            results = se.search(pattern, "D:/")
            d_results[pattern] = len(results)
            if len(results) > 0:
                print(f"  {pattern.upper()}: {len(results)} files")
        except Exception as e:
            print(f"  ❌ Error searching {pattern}: {e}")
    
    # Search E: drive if exists
    print("\n📍 Searching E:\ drive...")
    e_results = {}
    if Path("E:/").exists():
        for pattern in patterns[:10]:  # Limit for E: drive
            try:
                results = se.search(pattern, "E:/")
                e_results[pattern] = len(results)
                if len(results) > 0:
                    print(f"  {pattern.upper()}: {len(results)} files")
            except Exception as e:
                print(f"  ❌ Error searching {pattern}: {e}")
    else:
        print("  ⚠️  E:\ drive not found")
    
    # Special searches for specific directories
    print("\n🔍 Searching for specific directory patterns...")
    special_dirs = ['coba', 'cord', 'codebas', 'admin', 'backup', 'build']
    
    for dir_name in special_dirs:
        d_files = se.search(dir_name, "D:/")
        print(f"\n📂 {dir_name.upper()} directories in D:\: {len(d_files)}")
        if d_files:
            for f in d_files[:5]:  # Show first 5
                print(f"  📄 {f}")
            if len(d_files) > 5:
                print(f"  ... and {len(d_files)-5} more")
    
    # Elite Ops Engineer specific search
    print("\n🎯 Searching for Elite Ops Engineer components...")
    elite_patterns = ['elite_ops', 'elite_agent', 'omnicore_orchestrator', 'elite_engineer']
    
    for elite_pattern in elite_patterns:
        results = se.search(elite_pattern, "D:/")
        print(f"  {elite_pattern}: {len(results)} files")
        if results:
            for r in results[:3]:
                print(f"    📄 {r}")
    
    print("\n✅ Comprehensive search completed!")
    return {
        'd_drive': d_results,
        'e_drive': e_results,
        'total_patterns_searched': len(patterns)
    }

if __name__ == "__main__":
    results = comprehensive_drive_search()
    print(f"\n📊 Search Summary: Processed {results['total_patterns_searched']} patterns across multiple drives")