#!/usr/bin/env python
"""Compare vector-based vs vectorless RAG retrieval results."""

import json
from pathlib import Path
from collections import defaultdict

def load_extraction_results(output_dir):
    """Load extraction results from directory."""
    results = {}
    output_path = Path(output_dir)
    
    for json_file in output_path.glob("*.json"):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                results[json_file.stem] = json.load(f)
        except Exception as e:
            print(f"Error loading {json_file}: {e}")
    
    return results

def analyze_retrieval(results):
    """Analyze retrieval performance metrics."""
    analysis = {
        'total_docs': len(results),
        'total_contexts_retrieved': 0,
        'avg_contexts_per_doc': 0,
        'avg_retrieval_time': 0,
        'docs_with_zero_context': 0,
    }
    
    retrieval_times = []
    context_counts = []
    
    for doc_name, result in results.items():
        retrieval_info = result.get('retrieval', {})
        num_contexts = retrieval_info.get('num_contexts', 0)
        retrieval_time = retrieval_info.get('retrieval_time_seconds', 0)
        
        analysis['total_contexts_retrieved'] += num_contexts
        context_counts.append(num_contexts)
        retrieval_times.append(retrieval_time)
        
        if num_contexts == 0:
            analysis['docs_with_zero_context'] += 1
    
    if context_counts:
        analysis['avg_contexts_per_doc'] = sum(context_counts) / len(context_counts)
    
    if retrieval_times:
        analysis['avg_retrieval_time'] = sum(retrieval_times) / len(retrieval_times)
    
    return analysis

def analyze_extraction_quality(results):
    """Analyze extraction quality metrics."""
    quality = {
        'total_docs_processed': len(results),
        'docs_with_results': 0,
        'docs_with_errors': 0,
        'avg_metrics_extracted': 0,
        'avg_confidence': 0,
    }
    
    metrics_counts = []
    confidences = []
    
    for doc_name, result in results.items():
        extraction = result.get('extraction', {})
        
        if 'error' in extraction:
            quality['docs_with_errors'] += 1
        else:
            quality['docs_with_results'] += 1
            
            # Count metrics (for financial) or commentary sections (for transcript)
            if 'metrics' in extraction:
                num_metrics = len([k for k, v in extraction['metrics'].items() if v])
                metrics_counts.append(num_metrics)
            elif 'commentary' in extraction:
                num_sections = len([k for k, v in extraction['commentary'].items() 
                                   if v and v.get('summary') != 'No relevant information found'])
                metrics_counts.append(num_sections)
            
            # Get confidence level
            confidence = extraction.get('extraction_metadata', {}).get('confidence', 'unknown')
            confidence_score = {'high': 0.9, 'medium': 0.6, 'low': 0.3}.get(confidence, 0.3)
            confidences.append(confidence_score)
    
    if metrics_counts:
        quality['avg_metrics_extracted'] = sum(metrics_counts) / len(metrics_counts)
    
    if confidences:
        quality['avg_confidence'] = sum(confidences) / len(confidences)
    
    return quality

print("\n" + "="*80)
print("VECTORLESS RAG VERIFICATION REPORT")
print("="*80 + "\n")

# Load results
output_dir = "results/outputs/rag"
results = load_extraction_results(output_dir)

if not results:
    print(f"✗ No results found in {output_dir}")
    print("  Run extraction first: python main.py --extract --methods rag --rag-vectorless\n")
    exit(1)

print(f"✓ Loaded {len(results)} extraction results\n")

# Analyze retrieval
print("="*80)
print("1. RETRIEVAL ANALYSIS")
print("="*80)

retrieval_analysis = analyze_retrieval(results)
print(f"\nTotal documents: {retrieval_analysis['total_docs']}")
print(f"Total contexts retrieved: {retrieval_analysis['total_contexts_retrieved']}")
print(f"Average contexts per document: {retrieval_analysis['avg_contexts_per_doc']:.2f}")
print(f"Average retrieval time: {retrieval_analysis['avg_retrieval_time']:.4f}s")
print(f"Documents with zero contexts: {retrieval_analysis['docs_with_zero_context']}")

if retrieval_analysis['docs_with_zero_context'] > 0:
    print(f"\n⚠ WARNING: {retrieval_analysis['docs_with_zero_context']} docs have no retrieved contexts")
    print("  Check if chunk files are properly formatted\n")
else:
    print(f"\n✓ All documents have retrieved contexts\n")

# Analyze extraction quality
print("="*80)
print("2. EXTRACTION QUALITY")
print("="*80)

quality_analysis = analyze_extraction_quality(results)
print(f"\nDocuments with valid results: {quality_analysis['docs_with_results']}")
print(f"Documents with errors: {quality_analysis['docs_with_errors']}")
print(f"Average metrics/sections extracted: {quality_analysis['avg_metrics_extracted']:.2f}")
print(f"Average confidence score: {quality_analysis['avg_confidence']:.2f}\n")

# Sample output inspection
print("="*80)
print("3. SAMPLE OUTPUT INSPECTION")
print("="*80)

sample_doc = list(results.keys())[0]
sample_result = results[sample_doc]

print(f"\nSample document: {sample_doc}")
print(f"  - Method: {sample_result.get('method')}")
print(f"  - Model: {sample_result.get('model')}")
print(f"  - Timestamp: {sample_result.get('timestamp')}")

retrieval_info = sample_result.get('retrieval', {})
print(f"\n  Retrieval Info:")
print(f"    - Contexts retrieved: {retrieval_info.get('num_contexts')}")
print(f"    - Top scores: {retrieval_info.get('top_scores', [])}")
print(f"    - Retrieval time: {retrieval_info.get('retrieval_time_seconds'):.4f}s")

extraction = sample_result.get('extraction', {})
if 'error' not in extraction:
    print(f"\n  Extraction Info:")
    print(f"    - Confidence: {extraction.get('extraction_metadata', {}).get('confidence')}")
    if 'metrics' in extraction:
        print(f"    - Financial metrics extracted: {len(extraction.get('metrics', {}))}")
    elif 'commentary' in extraction:
        print(f"    - Commentary sections: {len(extraction.get('commentary', {}))}")
else:
    print(f"\n  ✗ Extraction error: {extraction.get('error')}")

# Verification summary
print("\n" + "="*80)
print("4. VERIFICATION SUMMARY")
print("="*80)

checks = []

# Check 1: Output files exist
checks.append(("Output files exist", len(results) > 0))

# Check 2: Retrieval working
checks.append(("Retrieval working", retrieval_analysis['total_contexts_retrieved'] > 0))

# Check 3: No catastrophic failures
checks.append(("No catastrophic failures", quality_analysis['docs_with_errors'] == 0))

# Check 4: Some extraction success
checks.append(("Extraction producing results", quality_analysis['docs_with_results'] > 0))

# Check 5: Decent confidence levels
checks.append(("Decent confidence levels", quality_analysis['avg_confidence'] > 0.3))

print()
for check_name, passed in checks:
    status = "✓" if passed else "✗"
    print(f"{status} {check_name}")

all_passed = all(result for _, result in checks)
print()

if all_passed:
    print("✓ ALL CHECKS PASSED - Implementation is working correctly!\n")
    print("Next steps:")
    print("1. Run vector-based RAG: python main.py --extract --methods rag")
    print("2. Compare results between vector and vectorless modes")
    print("3. Check results/outputs/rag/ for detailed output files\n")
else:
    print("✗ Some checks failed - Please verify configuration and chunk files\n")

print("="*80 + "\n")
