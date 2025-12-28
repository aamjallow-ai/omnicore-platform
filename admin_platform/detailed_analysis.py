#!/usr/bin/env python3
"""
Detailed Directory Pattern Analysis and Dashboard Component Catalog
"""

import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from search_infra import SearchEngine

def detailed_directory_analysis():
    """Perform detailed analysis of specific directory patterns"""
    print("🔍 Initializing OmniCore Search Engine for detailed analysis...")
    se = SearchEngine()
    
    # Search for specific directory patterns
    target_patterns = ['coba', 'cord', 'codebas']
    
    print("\n📂 Detailed Directory Pattern Analysis:")
    print("="*60)
    
    for pattern in target_patterns:
        print(f"\n🎯 Searching for '{pattern}' patterns...")
        results = se.search(pattern, "D:/")
        
        # Group by directory structure
        directories = {}
        files = []
        
        for result in results:
            path = Path(result)
            if path.is_dir():
                directories[str(path)] = list(path.rglob("*"))[:10]  # First 10 items
            elif path.is_file():
                files.append(str(path))
        
        print(f"  📁 Found {len(directories)} directories containing '{pattern}'")
        print(f"  📄 Found {len(files)} files containing '{pattern}'")
        
        if directories:
            print(f"  📂 Directory structures:")
            for dir_path, items in list(directories.items())[:3]:  # Show first 3
                print(f"    📍 {dir_path}")
                for item in items[:5]:  # Show first 5 items
                    print(f"      📄 {item.name}")
                if len(items) > 5:
                    print(f"      ... and {len(items)-5} more items")
        
        if files:
            print(f"  📄 Sample files:")
            for file in files[:5]:  # Show first 5 files
                print(f"    📄 {file}")
            if len(files) > 5:
                print(f"    ... and {len(files)-5} more files")

def catalog_dashboard_components():
    """Catalog all dashboard components with full feature sets"""
    print("\n\n📊 Dashboard Component Catalog:")
    print("="*60)
    
    se = SearchEngine()
    
    # Search for dashboard-related files
    dashboard_files = se.search('dashboard', "D:/")
    
    # Categorize by type
    categories = {
        'python_files': [],
        'html_templates': [],
        'javascript_files': [],
        'config_files': [],
        'api_files': [],
        'test_files': [],
        'other_files': []
    }
    
    for file_path in dashboard_files:
        path = Path(file_path)
        if not path.exists():
            continue
            
        ext = path.suffix.lower()
        
        if ext == '.py':
            categories['python_files'].append(file_path)
        elif ext in ['.html', '.htm']:
            categories['html_templates'].append(file_path)
        elif ext in ['.js', '.jsx', '.ts', '.tsx']:
            categories['javascript_files'].append(file_path)
        elif ext in ['.json', '.yaml', '.yml', '.toml']:
            categories['config_files'].append(file_path)
        elif 'api' in file_path.lower():
            categories['api_files'].append(file_path)
        elif 'test' in file_path.lower():
            categories['test_files'].append(file_path)
        else:
            categories['other_files'].append(file_path)
    
    # Display categorized results
    for category, files in categories.items():
        if files:
            print(f"\n📂 {category.replace('_', ' ').title()}:")
            print(f"   Total: {len(files)} files")
            
            # Show first 5 files in each category
            for file_path in files[:5]:
                path = Path(file_path)
                print(f"   📄 {path.name}")
                print(f"      📍 {path.parent}")
                
                # For Python files, try to extract class/function info
                if path.suffix == '.py' and path.exists():
                    try:
                        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                            content = f.read()
                            
                        classes = [line.strip() for line in content.split('\n') if line.strip().startswith('class ')]
                        functions = [line.strip() for line in content.split('\n') if line.strip().startswith('def ') and not line.strip().startswith('def __')]
                        
                        if classes:
                            print(f"      🏗️  Classes: {len(classes)}")
                            for cls in classes[:2]:
                                print(f"         📝 {cls[:60]}...")
                        
                        if functions:
                            print(f"      ⚙️  Functions: {len(functions)}")
                            for func in functions[:2]:
                                print(f"         🔧 {func[:60]}...")
                                
                    except Exception as e:
                        print(f"      ❌ Error analyzing file: {e}")
                
                print()
            
            if len(files) > 5:
                print(f"   ... and {len(files)-5} more files")

def generate_comprehensive_report():
    """Generate comprehensive file index mapping"""
    print("\n\n📋 Generating Comprehensive File Index Mapping:")
    print("="*60)
    
    se = SearchEngine()
    
    # Get all indexed files
    all_files = set()
    for token, files in se.index.items():
        all_files.update(files)
    
    print(f"📊 Total indexed files: {len(all_files)}")
    
    # Analyze file extensions
    extensions = {}
    for file_path in all_files:
        ext = Path(file_path).suffix.lower()
        extensions[ext] = extensions.get(ext, 0) + 1
    
    print(f"\n📄 File Type Distribution:")
    for ext, count in sorted(extensions.items(), key=lambda x: x[1], reverse=True)[:15]:
        ext_name = ext if ext else "(no extension)"
        print(f"   {ext_name}: {count} files")
    
    # Analyze directory structure
    directories = {}
    for file_path in all_files:
        dir_path = str(Path(file_path).parent)
        directories[dir_path] = directories.get(dir_path, 0) + 1
    
    print(f"\n📂 Top Directories by File Count:")
    for dir_path, count in sorted(directories.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"   {dir_path}: {count} files")
    
    return {
        'total_files': len(all_files),
        'extensions': extensions,
        'directories': directories
    }

if __name__ == "__main__":
    print("🚀 Starting Comprehensive Drive Analysis...")
    print("="*80)
    
    # Run all analyses
    detailed_directory_analysis()
    catalog_dashboard_components()
    report = generate_comprehensive_report()
    
    print(f"\n✅ Analysis Complete!")
    print(f"📊 Total files catalogued: {report['total_files']}")
    print(f"📄 Unique file extensions: {len(report['extensions'])}")
    print(f"📂 Unique directories: {len(report['directories'])}")