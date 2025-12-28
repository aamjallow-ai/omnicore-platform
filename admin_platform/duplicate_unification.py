#!/usr/bin/env python3
"""
Duplicate Detection and Unification System using OmniCore Indexing
Identifies duplicates and optimizes for highest quality versions
"""

import sys
import json
import hashlib
from pathlib import Path
from collections import defaultdict
from datetime import datetime
sys.path.insert(0, str(Path(__file__).parent))

from search_infra import SearchEngine

class DuplicateUnificationEngine:
    def __init__(self):
        self.se = SearchEngine()
        self.duplicate_groups = defaultdict(list)
        self.quality_scores = {}
        self.unification_plan = {}
        
    def analyze_file_quality(self, file_path, file_info):
        """Analyze file quality based on multiple criteria"""
        quality_score = 0
        
        # Size-based scoring (larger files often have more content)
        size_mb = file_info.get('size', 0) / (1024 * 1024)
        if size_mb > 0.1:  # Files larger than 100KB
            quality_score += 20
        elif size_mb > 0.01:  # Files larger than 10KB
            quality_score += 10
        
        # Recency scoring (newer files are often better)
        try:
            modified_date = datetime.fromisoformat(file_info.get('modified', ''))
            days_old = (datetime.now() - modified_date).days
            if days_old < 30:  # Recently modified
                quality_score += 15
            elif days_old < 90:  # Moderately recent
                quality_score += 10
        except:
            pass
        
        # Path-based scoring (prefer certain directories)
        file_path_lower = str(file_path).lower()
        if 'admin_backups' in file_path_lower and 'footballai' in file_path_lower:
            quality_score += 25  # Prefer latest backup versions
        elif 'omnicore' in file_path_lower and 'admin' in file_path_lower:
            quality_score += 20  # Prefer admin versions
        elif 'vendors' in file_path_lower:
            quality_score += 5   # Lower priority for vendor files
        
        # Extension-based scoring
        ext = file_info.get('extension', '').lower()
        quality_weights = {
            '.py': 15, '.js': 12, '.ts': 12, '.tsx': 10,
            '.html': 8, '.json': 8, '.yaml': 8, '.yml': 8,
            '.md': 5, '.txt': 3, '.go': 15, '.cpp': 12
        }
        quality_score += quality_weights.get(ext, 0)
        
        return quality_score
    
    def find_duplicates_by_name(self):
        """Find duplicates based on filename"""
        print("🔍 Finding duplicates by filename...")
        
        # Load comprehensive index
        index_path = Path("D:/OmniCore/reports/comprehensive_file_index.json")
        if not index_path.exists():
            print("❌ Comprehensive index not found. Run system_validation.py first.")
            return
        
        with open(index_path, 'r') as f:
            comprehensive_index = json.load(f)
        
        # Group files by name
        name_groups = defaultdict(list)
        for file_path, file_info in comprehensive_index['file_mappings'].items():
            file_name = file_info['name']
            name_groups[file_name].append((file_path, file_info))
        
        # Find actual duplicates (same name, multiple locations)
        duplicates_found = 0
        for file_name, file_list in name_groups.items():
            if len(file_list) > 1:
                # Analyze quality for each file
                for file_path, file_info in file_list:
                    quality_score = self.analyze_file_quality(file_path, file_info)
                    self.quality_scores[file_path] = quality_score
                
                # Sort by quality score (descending)
                sorted_files = sorted(file_list, key=lambda x: self.quality_scores[x[0]], reverse=True)
                
                self.duplicate_groups[file_name] = sorted_files
                duplicates_found += 1
                
                print(f"\n📄 Duplicate group: {file_name}")
                print(f"   Found {len(file_list)} instances:")
                for i, (file_path, file_info) in enumerate(sorted_files):
                    quality = self.quality_scores[file_path]
                    status = "🏆 RECOMMENDED" if i == 0 else f"Score: {quality}"
                    print(f"   {i+1}. {file_path} [{status}]")
                    print(f"      Size: {file_info['size']} bytes, Modified: {file_info['modified']}")
        
        print(f"\n✅ Found {duplicates_found} duplicate groups by filename")
        return duplicates_found
    
    def find_duplicates_by_content(self):
        """Find duplicates based on file content hash"""
        print("\n🔍 Finding duplicates by content hash...")
        
        # Load comprehensive index
        index_path = Path("D:/OmniCore/reports/comprehensive_file_index.json")
        with open(index_path, 'r') as f:
            comprehensive_index = json.load(f)
        
        # Group files by hash
        hash_groups = defaultdict(list)
        for file_path, file_info in comprehensive_index['file_mappings'].items():
            file_hash = file_info.get('hash')
            if file_hash and file_info.get('type') == 'file':
                hash_groups[file_hash].append((file_path, file_info))
        
        # Find content duplicates
        content_duplicates = 0
        for file_hash, file_list in hash_groups.items():
            if len(file_list) > 1:
                # Get the first filename as the representative
                representative_name = file_list[0][1]['name']
                
                print(f"\n🎯 Content duplicate group (hash: {file_hash[:8]}...)")
                print(f"   Representative: {representative_name}")
                print(f"   Found {len(file_list)} identical files:")
                
                for file_path, file_info in file_list:
                    print(f"   - {file_path}")
                
                content_duplicates += 1
        
        print(f"\n✅ Found {content_duplicates} content duplicate groups")
        return content_duplicates
    
    def generate_unification_plan(self):
        """Generate a plan for unifying duplicates"""
        print("\n📋 Generating Unification Plan...")
        
        if not self.duplicate_groups:
            print("❌ No duplicate groups found. Run duplicate detection first.")
            return
        
        unification_plan = {
            'metadata': {
                'generated_at': datetime.now().isoformat(),
                'total_duplicate_groups': len(self.duplicate_groups),
                'files_affected': sum(len(files) for files in self.duplicate_groups.values())
            },
            'unification_actions': [],
            'recommendations': []
        }
        
        for file_name, file_list in self.duplicate_groups.items():
            if len(file_list) > 1:
                # Select the highest quality file as the master
                master_file = file_list[0][0]  # First item is highest quality
                duplicate_files = [file_path for file_path, _ in file_list[1:]]
                
                action = {
                    'file_name': file_name,
                    'master_file': master_file,
                    'duplicate_files': duplicate_files,
                    'recommended_action': 'keep_master_remove_duplicates',
                    'quality_scores': {file_path: self.quality_scores[file_path] for file_path, _ in file_list}
                }
                
                unification_plan['unification_actions'].append(action)
                
                # Generate specific recommendations
                if len(duplicate_files) > 3:
                    recommendation = f"Consider creating a backup before removing {len(duplicate_files)} duplicates of '{file_name}'"
                    unification_plan['recommendations'].append(recommendation)
        
        # Save unification plan
        plan_path = Path("D:/OmniCore/reports/unification_plan.json")
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(plan_path, 'w') as f:
            json.dump(unification_plan, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Unification plan saved to: {plan_path}")
        print(f"📊 Total duplicate groups: {unification_plan['metadata']['total_duplicate_groups']}")
        print(f"📁 Files affected: {unification_plan['metadata']['files_affected']}")
        
        return unification_plan
    
    def execute_omnicore_optimization(self):
        """Execute OmniCore indexing optimization"""
        print("\n🚀 Executing OmniCore Indexing Optimization...")
        
        # Rebuild index with optimized structure
        print("📊 Rebuilding OmniCore index with optimization...")
        
        # Force rebuild of the index
        self.se.ensure_index("D:/OmniCore", max_age_sec=0)  # Force rebuild
        
        # Verify the new index
        new_index_size = len(self.se.index)
        print(f"✅ New index built with {new_index_size} entries")
        
        # Test search performance
        import time
        test_queries = ['dashboard', 'elite', 'omnicore', 'admin']
        
        performance_results = {}
        for query in test_queries:
            start_time = time.time()
            results = self.se.search(query, "D:/OmniCore")
            elapsed_time = time.time() - start_time
            performance_results[query] = {
                'results': len(results),
                'time': elapsed_time
            }
            print(f"   Query '{query}': {len(results)} results in {elapsed_time:.3f}s")
        
        return performance_results

def main():
    print("🎯 OmniCore Duplicate Unification and Optimization System")
    print("="*70)
    
    engine = DuplicateUnificationEngine()
    
    # Step 1: Find duplicates by filename
    name_duplicates = engine.find_duplicates_by_name()
    
    # Step 2: Find duplicates by content
    content_duplicates = engine.find_duplicates_by_content()
    
    # Step 3: Generate unification plan
    unification_plan = engine.generate_unification_plan()
    
    # Step 4: Execute OmniCore optimization
    optimization_results = engine.execute_omnicore_optimization()
    
    print(f"\n✅ Duplicate Unification and Optimization Complete!")
    print(f"📊 Filename duplicates found: {name_duplicates}")
    print(f"📄 Content duplicates found: {content_duplicates}")
    print(f"🎯 Optimization queries executed: {len(optimization_results)}")
    
    # Summary recommendations
    print(f"\n📋 Recommendations:")
    print(f"   1. Review the unification plan at: D:/OmniCore/reports/unification_plan.json")
    print(f"   2. Consider backing up files before removing duplicates")
    print(f"   3. Test the optimized search performance with your specific queries")
    print(f"   4. Monitor system performance after optimization")

if __name__ == "__main__":
    main()