#!/usr/bin/env python3
"""
Main entry point for Product Catalog Matching Pipeline

This script demonstrates the complete solution:
1. Extracts product data from PDF catalogs
2. Matches products using multi-factor scoring
3. Outputs results with confidence scores and explanations

Usage:
    python main.py                          # Run with defaults
    python main.py --min-confidence 0.6     # Only show high-confidence matches
    python main.py --help                   # Show all options
"""

import argparse
import sys
from pathlib import Path
import pandas as pd
import json
from final_extractor import FinalPDFExtractor, Product
from product_matcher import ProductMatcher, Match
from typing import List


def print_banner():
    """Print welcome banner"""
    print("="*80)
    print(" " * 20 + "PRODUCT CATALOG MATCHING PIPELINE")
    print(" " * 25 + "Sanovio Challenge Solution")
    print("="*80)
    print()


def extract_products(catalog_path: str, catalog_id: str, enrich_pzn: bool = False) -> List[Product]:
    """Extract products from a PDF catalog"""
    if not Path(catalog_path).exists():
        print(f"❌ Error: Catalog file not found: {catalog_path}")
        sys.exit(1)

    print(f"📄 Extracting from {catalog_path}...")
    extractor = FinalPDFExtractor()
    products = extractor.extract_from_pdf(catalog_path, catalog_id)
    print(f"   ✓ Extracted {len(products)} products")

    if enrich_pzn:
        extractor.enrich_with_pzn(products, catalog_path)
        enriched = sum(1 for p in products if p.pzn)
        print(f"   ✓ Enriched {enriched} products with PZN numbers")

    return products


def match_products(products_a: List[Product], products_b: List[Product],
                  min_confidence: float, tolerance_mm: float, tolerance_ml: float) -> List[Match]:
    """Match products using multi-factor scoring"""
    print(f"\n🔍 Matching products...")
    print(f"   Catalog A: {len(products_a)} products")
    print(f"   Catalog B: {len(products_b)} products")
    print(f"   Total comparisons: {len(products_a) * len(products_b)}")
    print(f"   Minimum confidence: {min_confidence}")

    # Convert to DataFrames
    df_a = pd.DataFrame([p.to_dict() for p in products_a])
    df_b = pd.DataFrame([p.to_dict() for p in products_b])

    # Create matcher and find matches
    matcher = ProductMatcher(tolerance_mm=tolerance_mm, tolerance_ml=tolerance_ml)
    matches = matcher.match_products(df_a, df_b, min_confidence=min_confidence)

    print(f"   ✓ Found {len(matches)} potential matches")

    return matches


def display_statistics(matches: List[Match]):
    """Display match statistics"""
    print("\n📊 Match Statistics")
    print("-" * 80)

    if not matches:
        print("   No matches found above confidence threshold")
        return

    # Group by confidence levels
    high = len([m for m in matches if m.confidence >= 0.8])
    medium = len([m for m in matches if 0.6 <= m.confidence < 0.8])
    low = len([m for m in matches if 0.4 <= m.confidence < 0.6])
    very_low = len([m for m in matches if m.confidence < 0.4])

    print(f"   High confidence (≥0.8):     {high:4d} matches")
    print(f"   Medium confidence (0.6-0.8): {medium:4d} matches")
    print(f"   Low confidence (0.4-0.6):    {low:4d} matches")
    print(f"   Very low (<0.4):             {very_low:4d} matches")

    # Calculate statistics
    confidences = [m.confidence for m in matches]
    print(f"\n   Average confidence: {sum(confidences)/len(confidences):.3f}")
    print(f"   Median confidence:  {sorted(confidences)[len(confidences)//2]:.3f}")
    print(f"   Max confidence:     {max(confidences):.3f}")
    print(f"   Min confidence:     {min(confidences):.3f}")


def display_top_matches(matches: List[Match], top_n: int = 10):
    """Display top N matches"""
    print(f"\n🏆 Top {min(top_n, len(matches))} Matches")
    print("="*80)

    for i, match in enumerate(matches[:top_n], 1):
        print(f"\n{i}. Confidence: {match.confidence:.3f}")
        # Build ID strings for each product
        id_a_parts = [p for p in [match.productA_article, match.productA_pzn, match.productA_product_number] if p]
        id_b_parts = [p for p in [match.productB_article, match.productB_pzn, match.productB_product_number] if p]
        id_a = " | ".join(id_a_parts) if id_a_parts else "N/A"
        id_b = " | ".join(id_b_parts) if id_b_parts else "N/A"
        print(f"   Product A: {match.productA_line}  [{id_a}]")
        print(f"   Product B: {match.productB_line}  [{id_b}]")
        print(f"   Explanation: {match.explanation}")

        # Show detailed scores for top 3
        if i <= 3 and match.match_details.get('scores'):
            scores = match.match_details['scores']
            print(f"   Detailed scores: {', '.join([f'{k}={v:.2f}' for k, v in scores.items()])}")


def save_results(matches: List[Match], output_csv: str, output_json: str):
    """Save results to CSV and JSON"""
    print(f"\n💾 Saving results...")

    # Save to CSV
    if matches:
        df = pd.DataFrame([m.to_dict() for m in matches])
        df.to_csv(output_csv, index=False)
        print(f"   ✓ CSV saved:  {output_csv}")

        # Save to JSON
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump([m.to_dict() for m in matches], f, indent=2, ensure_ascii=False)
        print(f"   ✓ JSON saved: {output_json}")
    else:
        print(f"   ⚠ No matches to save")


def generate_report(matches: List[Match], output_file: str):
    """Generate detailed text report"""
    print(f"   ✓ Report saved: {output_file}")

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("PRODUCT MATCHING ANALYSIS REPORT\n")
        f.write("="*80 + "\n\n")

        f.write(f"Total Matches: {len(matches)}\n\n")

        if not matches:
            f.write("No matches found above confidence threshold.\n")
            return

        # High confidence matches
        high = [m for m in matches if m.confidence >= 0.8]
        if high:
            f.write("HIGH CONFIDENCE MATCHES (≥0.8)\n")
            f.write("-"*80 + "\n\n")

            for i, match in enumerate(high[:20], 1):  # Top 20
                id_a_parts = [p for p in [match.productA_article, match.productA_pzn, match.productA_product_number] if p]
                id_b_parts = [p for p in [match.productB_article, match.productB_pzn, match.productB_product_number] if p]
                id_a = " | ".join(id_a_parts) if id_a_parts else "N/A"
                id_b = " | ".join(id_b_parts) if id_b_parts else "N/A"
                f.write(f"{i}. Confidence: {match.confidence:.3f}\n")
                f.write(f"   A: {match.productA_line}  [Art: {match.productA_article or 'N/A'}, PZN: {match.productA_pzn or 'N/A'}]\n")
                f.write(f"   B: {match.productB_line}  [Art: {match.productB_article or 'N/A'}, PZN: {match.productB_pzn or 'N/A'}]\n")
                f.write(f"   {match.explanation}\n\n")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Product Catalog Matching Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                    # Run with defaults (rule-based)
  python main.py --llm-extract                      # LLM extraction + rule-based matching (works with any PDF)
  python main.py --llm-extract --llm-provider openai # LLM extraction via GPT-4o
  python main.py --ai-mode                          # AI mode with Claude (extraction + matching via LLM)
  python main.py --ai-mode --llm-provider openai    # AI mode with GPT-4o
  python main.py --ai-mode --llm-model gpt-4-turbo  # Specify model
  python main.py --min-confidence 0.7               # Higher threshold
  python main.py --tolerance-mm 3.0                 # Stricter length matching
        """
    )

    parser.add_argument(
        '--catalog-a',
        default='product_catalog_01.pdf',
        help='Path to first catalog PDF (default: product_catalog_01.pdf)'
    )

    parser.add_argument(
        '--catalog-b',
        default='product_catalog_02.pdf',
        help='Path to second catalog PDF (default: product_catalog_02.pdf)'
    )

    parser.add_argument(
        '--min-confidence',
        type=float,
        default=0.4,
        help='Minimum confidence threshold (0.0-1.0, default: 0.4)'
    )

    parser.add_argument(
        '--tolerance-mm',
        type=float,
        default=5.0,
        help='Length matching tolerance in mm (default: 5.0)'
    )

    parser.add_argument(
        '--tolerance-ml',
        type=float,
        default=0.1,
        help='Volume matching tolerance in ml (default: 0.1)'
    )

    parser.add_argument(
        '--output-csv',
        default='matches.csv',
        help='Output CSV file (default: matches.csv)'
    )

    parser.add_argument(
        '--output-json',
        default='matches.json',
        help='Output JSON file (default: matches.json)'
    )

    parser.add_argument(
        '--output-report',
        default='report.txt',
        help='Output report file (default: report.txt)'
    )

    parser.add_argument(
        '--top-n',
        type=int,
        default=10,
        help='Number of top matches to display (default: 10)'
    )

    # LLM extraction mode
    parser.add_argument(
        '--llm-extract',
        action='store_true',
        default=False,
        help='Use LLM-based extraction (works with any PDF catalog) + rule-based matching'
    )

    # AI mode arguments
    parser.add_argument(
        '--ai-mode',
        action='store_true',
        default=False,
        help='Use AI/LLM-based matching instead of rule-based scoring'
    )

    parser.add_argument(
        '--llm-provider',
        choices=['anthropic', 'openai'],
        default='anthropic',
        help='LLM provider for AI mode (default: anthropic)'
    )

    parser.add_argument(
        '--llm-model',
        default=None,
        help='Override the default LLM model (e.g., claude-sonnet-4-20250514, gpt-4o)'
    )

    args = parser.parse_args()

    # Print banner
    print_banner()

    if args.ai_mode:
        # AI mode: send raw PDF text to LLM for matching
        from ai_matcher import ai_match_products

        print(f"MODE: AI/LLM-based matching ({args.llm_provider})")
        print("=" * 80)

        # Verify catalog files exist
        for path in [args.catalog_a, args.catalog_b]:
            if not Path(path).exists():
                print(f"Error: Catalog file not found: {path}")
                sys.exit(1)

        print("\nSTEP 1: AI MATCHING")
        print("-" * 80)
        matches = ai_match_products(
            catalog_a_path=args.catalog_a,
            catalog_b_path=args.catalog_b,
            provider_name=args.llm_provider,
            model=args.llm_model,
            min_confidence=args.min_confidence,
        )
    elif args.llm_extract:
        # LLM extraction mode: LLM extracts products, rule-based matcher scores them
        from llm_extractor import LLMProductExtractor

        print(f"MODE: LLM extraction + rule-based matching ({args.llm_provider})")
        print("=" * 80)

        for path in [args.catalog_a, args.catalog_b]:
            if not Path(path).exists():
                print(f"Error: Catalog file not found: {path}")
                sys.exit(1)

        # Step 1: LLM-based extraction
        print("\nSTEP 1: LLM EXTRACTION")
        print("-" * 80)
        extractor = LLMProductExtractor(
            provider=args.llm_provider,
            model=args.llm_model,
        )
        print(f"Extracting from {args.catalog_a}...")
        products_a = extractor.extract_from_pdf(args.catalog_a, "catalog_a")
        print(f"Extracting from {args.catalog_b}...")
        products_b = extractor.extract_from_pdf(args.catalog_b, "catalog_b")

        # Step 2: Rule-based matching
        print("\nSTEP 2: MATCHING")
        print("-" * 80)
        matches = match_products(
            products_a, products_b,
            args.min_confidence,
            args.tolerance_mm,
            args.tolerance_ml
        )
    else:
        # Rule-based mode: regex extraction + scoring
        print("MODE: Rule-based matching")
        print("=" * 80)

        # Step 1: Extract products
        print("\nSTEP 1: EXTRACTION")
        print("-" * 80)
        products_a = extract_products(args.catalog_a, "catalog_a")
        products_b = extract_products(args.catalog_b, "catalog_b", enrich_pzn=True)

        # Step 2: Match products
        print("\nSTEP 2: MATCHING")
        print("-" * 80)
        matches = match_products(
            products_a, products_b,
            args.min_confidence,
            args.tolerance_mm,
            args.tolerance_ml
        )

    # Display results
    print("\nRESULTS")
    print("-" * 80)
    display_statistics(matches)
    display_top_matches(matches, args.top_n)

    # Save results
    print("\nOUTPUT")
    print("-" * 80)
    save_results(matches, args.output_csv, args.output_json)
    generate_report(matches, args.output_report)

    print("\n" + "="*80)
    print("✅ PIPELINE COMPLETE")
    print("="*80)
    print(f"\nResults saved to:")
    print(f"  - {args.output_csv}")
    print(f"  - {args.output_json}")
    print(f"  - {args.output_report}")
    print()


if __name__ == "__main__":
    main()
