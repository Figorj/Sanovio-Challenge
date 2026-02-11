#!/usr/bin/env python3
"""
Product Matcher - Match and compare products across catalogs with confidence scoring
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
import Levenshtein
import json
import re


@dataclass
class Match:
    """Represents a match between two products"""
    productA_id: str  # From catalog A
    productB_id: str  # From catalog B
    productA_line: str
    productB_line: str
    confidence: float  # 0.0 to 1.0
    explanation: str
    match_details: Dict = field(default_factory=dict)
    productA_article: str = ''
    productA_pzn: str = ''
    productA_product_number: str = ''
    productB_article: str = ''
    productB_pzn: str = ''
    productB_product_number: str = ''

    def to_dict(self):
        return {
            'productA_id': self.productA_id,
            'productA_article_number': self.productA_article,
            'productA_pzn': self.productA_pzn,
            'productA_product_number': self.productA_product_number,
            'productB_id': self.productB_id,
            'productB_article_number': self.productB_article,
            'productB_pzn': self.productB_pzn,
            'productB_product_number': self.productB_product_number,
            'productA_line': self.productA_line,
            'productB_line': self.productB_line,
            'confidence': round(self.confidence, 3),
            'explanation': self.explanation,
            'match_details': self.match_details
        }


class ProductMatcher:
    """Advanced product matching with multi-factor scoring"""

    def __init__(self, tolerance_mm: float = 2.0, tolerance_ml: float = 0.05):
        """
        Args:
            tolerance_mm: Acceptable difference in length/diameter (mm)
            tolerance_ml: Acceptable difference in volume (ml)
        """
        self.tolerance_mm = tolerance_mm
        self.tolerance_ml = tolerance_ml

        # Feature weights for scoring
        self.weights = {
            'gauge': 0.25,        # Exact gauge match is very important
            'length': 0.20,       # Length is important for needles
            'size': 0.20,         # Volume is important for syringes
            'diameter': 0.15,     # Diameter is related to gauge
            'luer_type': 0.10,    # Connection type matters
            'color': 0.05,        # Color coding is useful but varies
            'safety': 0.05,       # Safety features
        }

    # Gauge window for sub-blocking: a needle is only compared against
    # needles whose gauge is within +/-2 (partial credit range).
    GAUGE_WINDOW = 2

    @staticmethod
    def _classify_product(product: pd.Series) -> str:
        """Classify a product into a block type for efficient matching."""
        has_gauge = pd.notna(product.get('gauge'))
        has_volume = pd.notna(product.get('size_ml'))
        if has_gauge:
            return 'needle'   # includes syringe+needle combos; gauge is their primary attribute
        elif has_volume:
            return 'syringe'
        else:
            return 'other'

    @staticmethod
    def _parse_gauge_num(gauge_val) -> Optional[int]:
        """Extract the numeric gauge value (e.g. '21G' -> 21). Returns None on failure."""
        if pd.isna(gauge_val) or gauge_val is None:
            return None
        m = re.search(r'\d+', str(gauge_val))
        return int(m.group()) if m else None

    @staticmethod
    def _safe_str(val):
        """Convert a value to string, treating NaN/None as empty."""
        if pd.isna(val) or val is None:
            return ''
        s = str(val)
        if s.endswith('.0') and s[:-2].isdigit():
            s = s[:-2]
        return s

    def match_products(self, products_A: pd.DataFrame, products_B: pd.DataFrame,
                      min_confidence: float = 0.4) -> List[Match]:
        """
        Match products from catalog A to catalog B using two-level blocking.

        Level 1: Products are classified by type (needle, syringe, other).
        Level 2: Needles are sub-blocked by gauge (+/-2 window).

        Args:
            products_A: DataFrame with products from catalog A
            products_B: DataFrame with products from catalog B
            min_confidence: Minimum confidence score to include in results

        Returns:
            List of Match objects, sorted by confidence (highest first)
        """
        # --- Level 1: classify products by type ---
        blocks_A: Dict[str, List[Tuple[int, pd.Series]]] = {'needle': [], 'syringe': [], 'other': []}
        blocks_B: Dict[str, List[Tuple[int, pd.Series]]] = {'needle': [], 'syringe': [], 'other': []}

        for row in products_A.itertuples():
            idx = row.Index
            product = products_A.loc[idx]
            blocks_A[self._classify_product(product)].append((idx, product))
        for row in products_B.itertuples():
            idx = row.Index
            product = products_B.loc[idx]
            blocks_B[self._classify_product(product)].append((idx, product))

        # --- Level 2: sub-block needles by gauge ---
        # Build a dict mapping gauge_num -> list of (idx, product) for catalog B needles
        gauge_index_B: Dict[int, List[Tuple[int, pd.Series]]] = {}
        needles_b_no_gauge: List[Tuple[int, pd.Series]] = []
        for idx_b, prod_b in blocks_B['needle']:
            g = self._parse_gauge_num(prod_b.get('gauge'))
            if g is not None:
                if g not in gauge_index_B:
                    gauge_index_B[g] = []
                gauge_index_B[g].append((idx_b, prod_b))
            else:
                needles_b_no_gauge.append((idx_b, prod_b))

        # Build comparison pairs using gauge sub-blocking for needles
        comparison_pairs = []
        for idx_a, prod_a in blocks_A['needle']:
            g_a = self._parse_gauge_num(prod_a.get('gauge'))
            if g_a is not None:
                # Only compare against needles within gauge window
                for g_b in range(g_a - self.GAUGE_WINDOW, g_a + self.GAUGE_WINDOW + 1):
                    for idx_b, prod_b in gauge_index_B.get(g_b, []):
                        comparison_pairs.append((idx_a, prod_a, idx_b, prod_b))
                # Also compare against needles with no parseable gauge
                for idx_b, prod_b in needles_b_no_gauge:
                    comparison_pairs.append((idx_a, prod_a, idx_b, prod_b))
            else:
                # No gauge on product A: compare against all B needles
                for idx_b, prod_b in blocks_B['needle']:
                    comparison_pairs.append((idx_a, prod_a, idx_b, prod_b))

        # Syringes: compare all A syringes vs all B syringes
        for idx_a, prod_a in blocks_A['syringe']:
            for idx_b, prod_b in blocks_B['syringe']:
                comparison_pairs.append((idx_a, prod_a, idx_b, prod_b))

        # 'other' products compare against ALL of catalog B (fallback)
        all_B = list(blocks_B['needle']) + list(blocks_B['syringe']) + list(blocks_B['other'])
        for idx_a, prod_a in blocks_A['other']:
            for idx_b, prod_b in all_B:
                comparison_pairs.append((idx_a, prod_a, idx_b, prod_b))

        total_brute = len(products_A) * len(products_B)
        total_blocked = len(comparison_pairs)
        print(f"   Blocking: needle={len(blocks_A['needle'])}x{len(blocks_B['needle'])}, "
              f"syringe={len(blocks_A['syringe'])}x{len(blocks_B['syringe'])}, "
              f"other={len(blocks_A['other'])}x{len(products_B)}")
        print(f"   Comparisons: {total_blocked} (blocked) vs {total_brute} (brute-force)")

        # --- Score all pairs and collect matches ---
        matches = []
        per_product_candidates: Dict[int, List[Match]] = {}

        for idx_a, product_a, idx_b, product_b in comparison_pairs:
            score, details = self._calculate_match_score(product_a, product_b, min_confidence)

            if score >= min_confidence:
                explanation = self._generate_explanation(product_a, product_b, details)

                match = Match(
                    productA_id=f"{self._safe_str(product_a.get('article_number'))}_{idx_a}",
                    productB_id=f"{self._safe_str(product_b.get('article_number'))}_{idx_b}",
                    productA_line=product_a.get('product_line', ''),
                    productB_line=product_b.get('product_line', ''),
                    confidence=score,
                    explanation=explanation,
                    match_details=details,
                    productA_article=self._safe_str(product_a.get('article_number')),
                    productA_pzn=self._safe_str(product_a.get('pzn')),
                    productA_product_number=self._safe_str(product_a.get('product_number')),
                    productB_article=self._safe_str(product_b.get('article_number')),
                    productB_pzn=self._safe_str(product_b.get('pzn')),
                    productB_product_number=self._safe_str(product_b.get('product_number')),
                )
                if idx_a not in per_product_candidates:
                    per_product_candidates[idx_a] = []
                per_product_candidates[idx_a].append(match)

        # Keep top 3 matches per product in A
        for idx_a, candidates in per_product_candidates.items():
            candidates.sort(key=lambda m: m.confidence, reverse=True)
            matches.extend(candidates[:3])

        # Sort all matches by confidence
        matches.sort(key=lambda m: m.confidence, reverse=True)

        return matches

    def _calculate_match_score(self, product_a: pd.Series, product_b: pd.Series,
                              min_confidence: float = 0.0) -> Tuple[float, Dict]:
        """
        Calculate match score between two products with early exit.

        Checks the highest-weight features first (gauge, length, volume,
        diameter, luer). If fewer than 2 of these match, bails out
        immediately instead of computing color/safety scores.

        Returns:
            (score, details) where score is 0.0-1.0 and details contains match info
        """
        details: Dict = {'scores': {}}

        total_score = 0.0
        total_weight = 0.0
        important_matches = 0  # count of gauge/length/size/diameter/luer matches

        # 1. Gauge matching (weight: 0.25)
        gauge_a = product_a.get('gauge')
        gauge_b = product_b.get('gauge')

        if pd.notna(gauge_a) and pd.notna(gauge_b):
            if gauge_a == gauge_b:
                important_matches += 1
                details['scores']['gauge'] = 1.0
                total_score += self.weights['gauge']
            else:
                num_a = self._parse_gauge_num(gauge_a)
                num_b = self._parse_gauge_num(gauge_b)
                if num_a is not None and num_b is not None:
                    diff = abs(num_a - num_b)
                    if diff <= 1:
                        details['scores']['gauge'] = 0.5
                        total_score += self.weights['gauge'] * 0.5
                    elif diff <= 2:
                        details['scores']['gauge'] = 0.25
                        total_score += self.weights['gauge'] * 0.25
            total_weight += self.weights['gauge']

        # 2. Length matching (weight: 0.20)
        length_a = product_a.get('length_mm')
        length_b = product_b.get('length_mm')

        if pd.notna(length_a) and pd.notna(length_b):
            diff = abs(float(length_a) - float(length_b))
            if diff == 0:
                important_matches += 1
                details['scores']['length'] = 1.0
                total_score += self.weights['length']
            elif diff <= self.tolerance_mm:
                important_matches += 1
                score = 1.0 - (diff / self.tolerance_mm) * 0.5
                details['scores']['length'] = score
                total_score += self.weights['length'] * score
            total_weight += self.weights['length']

        # 3. Size/Volume matching (weight: 0.20)
        size_a = product_a.get('size_ml')
        size_b = product_b.get('size_ml')

        if pd.notna(size_a) and pd.notna(size_b):
            diff = abs(float(size_a) - float(size_b))
            if diff == 0:
                important_matches += 1
                details['scores']['size'] = 1.0
                total_score += self.weights['size']
            elif diff <= self.tolerance_ml:
                important_matches += 1
                score = 1.0 - (diff / self.tolerance_ml) * 0.5
                details['scores']['size'] = score
                total_score += self.weights['size'] * score
            total_weight += self.weights['size']

        # 4. Diameter matching (weight: 0.15)
        diameter_a = product_a.get('outer_diameter_mm')
        diameter_b = product_b.get('outer_diameter_mm')

        if pd.notna(diameter_a) and pd.notna(diameter_b):
            diff = abs(float(diameter_a) - float(diameter_b))
            if diff <= 0.05:
                important_matches += 1
                details['scores']['diameter'] = 1.0
                total_score += self.weights['diameter']
            elif diff <= 0.1:
                details['scores']['diameter'] = 0.5
                total_score += self.weights['diameter'] * 0.5
            total_weight += self.weights['diameter']

        # 5. Luer type matching (weight: 0.10)
        luer_a = product_a.get('luer_type')
        luer_b = product_b.get('luer_type')

        if pd.notna(luer_a) and pd.notna(luer_b):
            if str(luer_a).lower() == str(luer_b).lower():
                important_matches += 1
                details['scores']['luer_type'] = 1.0
                total_score += self.weights['luer_type']
            elif 'luer' in str(luer_a).lower() and 'luer' in str(luer_b).lower():
                details['scores']['luer_type'] = 0.5
                total_score += self.weights['luer_type'] * 0.5
            total_weight += self.weights['luer_type']

        # --- Early exit: if fewer than 2 important features matched, score is 0 ---
        if important_matches < 2:
            details['rejection_reason'] = f'Only {important_matches} important feature(s) matched'
            return 0.0, details

        # Also check minimum weight coverage before computing remaining features
        min_weight_threshold = 0.4
        if total_weight < min_weight_threshold:
            details['rejection_reason'] = f'Insufficient feature overlap (weight={total_weight:.2f} < {min_weight_threshold})'
            return 0.0, details

        # --- Remaining low-weight features (only computed for viable pairs) ---

        # 6. Color matching (weight: 0.05)
        color_a = product_a.get('color_code')
        color_b = product_b.get('color_code')

        if pd.notna(color_a) and pd.notna(color_b):
            color_a_str = str(color_a).lower()
            color_b_str = str(color_b).lower()

            if color_a_str == color_b_str:
                details['scores']['color'] = 1.0
                total_score += self.weights['color']
            else:
                similarity = Levenshtein.ratio(color_a_str, color_b_str)
                if similarity >= 0.7:
                    details['scores']['color'] = similarity
                    total_score += self.weights['color'] * similarity
            total_weight += self.weights['color']

        # 7. Safety features matching (weight: 0.05)
        safety_a = product_a.get('has_safety_feature', False)
        safety_b = product_b.get('has_safety_feature', False)

        if safety_a == safety_b:
            details['scores']['safety'] = 1.0
            total_score += self.weights['safety']
        elif safety_a or safety_b:
            details['scores']['safety'] = 0.3
            total_score += self.weights['safety'] * 0.3
        total_weight += self.weights['safety']

        # Calculate final score
        final_score = total_score / total_weight if total_weight > 0 else 0.0

        details['total_weight'] = total_weight
        details['raw_score'] = total_score

        return final_score, details

    def _generate_explanation(self, product_a: pd.Series, product_b: pd.Series,
                            details: Dict) -> str:
        """Generate human-readable explanation of the match"""
        if 'rejection_reason' in details:
            return f"❌ {details['rejection_reason']}"

        scores = details.get('scores', {})
        explanations = []

        if 'gauge' in scores:
            explanations.append(f"Gauge {product_a.get('gauge')} match")

        if 'length' in scores:
            length_a = product_a.get('length_mm')
            length_b = product_b.get('length_mm')
            if pd.notna(length_a) and pd.notna(length_b):
                explanations.append(f"Length ~{length_a}mm / {length_b}mm")

        if 'size' in scores:
            size_a = product_a.get('size_ml')
            size_b = product_b.get('size_ml')
            if pd.notna(size_a) and pd.notna(size_b):
                explanations.append(f"Volume {size_a}ml / {size_b}ml")

        if 'diameter' in scores:
            explanations.append("Diameter match")

        if 'luer_type' in scores:
            explanations.append(f"{product_a.get('luer_type')} match")

        if 'color' in scores:
            explanations.append(f"Color {product_a.get('color_code')} match")

        # Differences
        differences = []

        safety_score = scores.get('safety')
        if safety_score is not None and safety_score < 1.0:
            differences.append("safety features differ")

        if product_a.get('product_line') != product_b.get('product_line'):
            differences.append("product line differs")

        if explanations:
            explanation = "; ".join(explanations)
            if differences:
                explanation += " | Differences: " + ", ".join(differences)
        else:
            explanation = "Low confidence match - " + (differences[0] if differences else "few matching attributes")

        return explanation


def main():
    """Run product matching pipeline"""
    print("="*80)
    print("PRODUCT MATCHING PIPELINE")
    print("="*80)

    # Load extracted products
    print("\nLoading products from catalogs...")
    df_catalog_01 = pd.read_csv("products_catalog_01.csv")
    df_catalog_02 = pd.read_csv("products_catalog_02.csv")

    print(f"Catalog 01: {len(df_catalog_01)} products")
    print(f"Catalog 02: {len(df_catalog_02)} products")

    # Initialize matcher
    matcher = ProductMatcher(tolerance_mm=3.0, tolerance_ml=0.1)

    # Match products
    print("\nMatching products...")
    matches = matcher.match_products(df_catalog_01, df_catalog_02, min_confidence=0.3)

    print(f"\nFound {len(matches)} potential matches (confidence >= 0.3)")

    # Display top matches
    print("\n" + "="*80)
    print("TOP 20 MATCHES")
    print("="*80)

    for i, match in enumerate(matches[:20], 1):
        print(f"\n{i}. Confidence: {match.confidence:.3f}")
        print(f"   A: {match.productA_line} (ID: {match.productA_id})")
        print(f"   B: {match.productB_line} (ID: {match.productB_id})")
        print(f"   Explanation: {match.explanation}")

    # Save results to CSV
    matches_df = pd.DataFrame([m.to_dict() for m in matches])
    matches_df.to_csv("product_matches.csv", index=False)

    print("\n" + "="*80)
    print("✓ Matches saved to product_matches.csv")
    print("="*80)

    # Save detailed JSON
    with open("product_matches.json", "w", encoding="utf-8") as f:
        json.dump([m.to_dict() for m in matches], f, indent=2, ensure_ascii=False)

    print("✓ Detailed matches saved to product_matches.json")

    # Statistics
    print("\n" + "="*80)
    print("MATCHING STATISTICS")
    print("="*80)
    print(f"Total matches found: {len(matches)}")
    print(f"High confidence (>0.8): {len([m for m in matches if m.confidence > 0.8])}")
    print(f"Medium confidence (0.6-0.8): {len([m for m in matches if 0.6 <= m.confidence <= 0.8])}")
    print(f"Low confidence (0.4-0.6): {len([m for m in matches if 0.4 <= m.confidence < 0.6])}")
    print(f"Very low (<0.4): {len([m for m in matches if m.confidence < 0.4])}")

    if matches:
        print(f"\nAverage confidence: {np.mean([m.confidence for m in matches]):.3f}")
        print(f"Median confidence: {np.median([m.confidence for m in matches]):.3f}")


if __name__ == "__main__":
    main()
