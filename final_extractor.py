#!/usr/bin/env python3
"""
Final PDF Product Extractor - Based on actual PDF text format
Improved version with comprehensive pattern coverage for both catalogs.
"""
import pdfplumber
import re
import pandas as pd
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
import json


@dataclass
class Product:
    """Product data model"""
    catalog: str
    page: int
    product_line: str
    size_ml: Optional[float] = None
    gauge: Optional[str] = None
    length_mm: Optional[float] = None
    outer_diameter_mm: Optional[float] = None
    inner_diameter_mm: Optional[float] = None
    wall_thickness: Optional[str] = None
    luer_type: Optional[str] = None
    color_code: Optional[str] = None
    has_safety_feature: bool = False
    article_number: Optional[str] = None
    pzn: Optional[str] = None
    product_number: Optional[str] = None
    raw_text: str = ""

    def to_dict(self):
        return asdict(self)


# Unicode fraction characters to decimal mapping
UNICODE_FRACTIONS = {
    '½': '1/2', '¼': '1/4', '¾': '3/4',
    '⅛': '1/8', '⅜': '3/8', '⅝': '5/8', '⅞': '7/8',
    '⅓': '1/3', '⅔': '2/3',
    '⅕': '1/5', '⅖': '2/5', '⅗': '3/5', '⅘': '4/5',
    '⅙': '1/6', '⅚': '5/6',
    '⅐': '1/7', '⅑': '1/9', '⅒': '1/10',
    '⅞': '7/8',
}


def normalize_text(text: str) -> str:
    """Replace Unicode fractions and quotes with ASCII equivalents."""
    for uf, af in UNICODE_FRACTIONS.items():
        text = text.replace(uf, af)
    # Normalize Unicode quotes to ASCII
    text = text.replace('\u201c', '"')  # left double quotation mark
    text = text.replace('\u201d', '"')  # right double quotation mark
    text = text.replace('\u201e', '"')  # double low-9 quotation mark
    text = text.replace('\u2033', '"')  # double prime
    text = text.replace('\u02BA', '"')  # modifier letter double prime
    return text


def parse_german_float(s: str) -> float:
    """Convert a German-format number string to float (comma -> period)."""
    return float(s.replace(',', '.'))


class FinalPDFExtractor:
    """Production-ready extractor based on actual PDF structure"""

    def __init__(self):
        # Gauge to diameter mapping (ISO standard)
        self.gauge_to_mm = {
            '16G': 1.6, '17G': 1.4, '18G': 1.2, '19G': 1.07,
            '20G': 0.9, '21G': 0.8, '22G': 0.7, '23G': 0.6,
            '24G': 0.55, '25G': 0.5, '26G': 0.45, '27G': 0.4,
            '29G': 0.33, '30G': 0.3, '31G': 0.26, '32G': 0.23,
        }

        # German color translations
        self.color_map = {
            'gelb': 'yellow', 'grau': 'grey', 'orange': 'orange',
            'blau': 'blue', 'grün': 'green', 'rosa': 'pink',
            'rot': 'red', 'weiß': 'white', 'flieder': 'lilac',
            'stumpf': 'blunt', 'braun': 'brown', 'schwarz': 'black',
        }

        # Track seen article numbers to avoid duplicates
        self._seen_articles = set()

    def extract_from_pdf(self, pdf_path: str, catalog_id: str) -> List[Product]:
        """Extract all products from PDF"""
        products = []
        self._seen_articles = set()

        with pdfplumber.open(pdf_path) as pdf:
            current_product_line = ""

            for page_num, page in enumerate(pdf.pages, 1):
                text = page.extract_text()
                if not text:
                    continue

                # Normalize Unicode fractions
                text = normalize_text(text)
                lines = text.split('\n')

                for line in lines:
                    # Detect product line headers
                    new_header = self._detect_product_line_header(line)
                    if new_header:
                        current_product_line = new_header
                        continue

                    # Try all parsing strategies
                    line_products = self._parse_line(
                        line, page_num, catalog_id, current_product_line
                    )
                    products.extend(line_products)

        return products

    def _detect_product_line_header(self, line: str) -> Optional[str]:
        """Detect and return product line header, or None if not a header."""
        # Skip lines that contain product data patterns
        if re.search(r'\d+\s*G\s+(x\s+)?[\d/]', line):
            return None
        if re.search(r'\d+[.,]\d+\s*mm\s*x', line):
            return None
        if re.search(r'\d+[.,]\d+\s*ml\s+\d', line):
            return None

        markers = [
            'BD Eclipse™', 'BD SafetyGlide™', 'BD Microlance™',
            'BD Discardit™', 'BD Plastipak™', 'BD Blunt', 'BD Nokor™',
            'BD Emerald™', 'BD® Blunt', 'BD® Convenience', 'BD® Oral',
            'BD® General',
            'Injekt®', 'Omnifix®', 'Omnican®', 'Sterican®',
            'Sterifix®', 'SOL-M™', 'Exadoral®', 'Solofix®',
            'Original Perfusor®', 'Perifix®',
        ]

        for marker in markers:
            if marker in line:
                return line.strip()
        return None

    def _add_product(self, products: List[Product], product: Product) -> bool:
        """Add product if not a duplicate (by article_number)."""
        key = product.article_number
        if key and key in self._seen_articles:
            return False
        if key:
            self._seen_articles.add(key)
        products.append(product)
        return True

    def _parse_line(self, line: str, page_num: int, catalog_id: str,
                    product_line: str) -> List[Product]:
        """Try all parsing patterns on a line. Returns list of extracted products."""
        products = []

        # Skip obvious non-product lines
        stripped = line.strip()
        if not stripped:
            return products
        skip_keywords = ['Größe', 'Farbcode', 'Gauge x', 'Außendurch', 'Kanülen-',
                         'Produkt-Nr', 'Verkaufseinheit', '*Außendurchmesser',
                         'Produkteigenschaften', 'Anwendervorteile', 'gefertigt nach',
                         'Pharmazentralnummern', 'nur für Deutschland']
        if any(kw in stripped for kw in skip_keywords):
            return products

        # Determine if this is a safety product
        is_safety = any(kw in product_line.lower()
                        for kw in ['safety', 'sicherheit', 'schutz'])

        # Detect luer type from product line context
        luer_type = self._detect_luer_type(product_line)

        # === BD CATALOG PATTERNS ===

        # 1. BD needle pattern (with wall thickness and color)
        # Handles both simple (1/2") and compound (1 1/2") inch sizes
        # Example: "30 G 1/2" 0,3 13 regulär gelb 305771 100 / 1.200"
        # Example: "21 G 1 1/2" 0,8 40 dünnwandig grün 305895 100 / 1.200"
        bd_needle_pat = (
            r'(\d+)\s*G\s+'
            r'(?:\d+\s+)?'               # optional whole number before fraction (e.g. "1 " in "1 1/2")
            r'[\d/]+"?\s+'               # fraction + optional quote
            r'(?:–\s*Nr\.\s*\d+\s+)?'   # optional "– Nr. 18" suffix
            r'(\d+[.,]\d+)\s+'           # outer diameter
            r'(\d+(?:[.,]\d+)?)\s+'      # length in mm (may have decimal like 12,7)
            r'(regulär|dünnwandig)\s+'   # wall thickness
            r'(\w+)\s+'                  # color
            r'(\d{5,6})\s+'              # product number
        )
        for m in re.finditer(bd_needle_pat, line):
            gauge_num = m.group(1)
            diameter = parse_german_float(m.group(2))
            length = parse_german_float(m.group(3))
            wall = 'regular' if 'regul' in m.group(4) else 'thin'
            color = m.group(5)
            prod_num = m.group(6)

            self._add_product(products, Product(
                catalog=catalog_id, page=page_num,
                product_line=product_line or "Unknown",
                gauge=f"{gauge_num}G",
                outer_diameter_mm=diameter,
                length_mm=length,
                wall_thickness=wall,
                color_code=color,
                has_safety_feature=is_safety,
                product_number=prod_num,
                raw_text=stripped[:150],
            ))

        if products:
            return products

        # 2. BD Blunt Fill / Nokor needles (no wall thickness)
        # Example: "18 G 1 1/2" 1,2 40 rot 303129 100 / 5.000"
        bd_blunt_pat = (
            r'(\d+)\s*G\s+'
            r'(?:\d+\s+)?[\d/]+"?\s+'
            r'(?:mit\s+Filter\s+)?'  # optional "mit Filter" for filter needles
            r'(\d+[.,]\d+)\s+'
            r'(\d+)\s+'
            r'(rot|flieder|rosa|gelb|grau|orange|blau|grün|weiß|braun|stumpf)\s+'
            r'(\d{5,6})\s+'
        )
        for m in re.finditer(bd_blunt_pat, line):
            gauge_num = m.group(1)
            diameter = parse_german_float(m.group(2))
            length = float(m.group(3))
            color = m.group(4)
            prod_num = m.group(5)

            self._add_product(products, Product(
                catalog=catalog_id, page=page_num,
                product_line=product_line or "Unknown",
                gauge=f"{gauge_num}G",
                outer_diameter_mm=diameter,
                length_mm=length,
                color_code=color,
                has_safety_feature=is_safety,
                product_number=prod_num,
                raw_text=stripped[:150],
            ))

        if products:
            return products

        # 3. BD SafetyGlide syringe system (syringe + needle combo)
        # Example: "1 ml 27 G 1/2" 0,40 13 grau 305945 100 / 400"
        bd_syringe_needle_pat = (
            r'(\d+)\s*ml\s+'
            r'(\d+)\s*G\s+'
            r'(?:\d+\s+)?[\d/]+"?\s+'
            r'(\d+[.,]\d+)\s+'
            r'(\d+(?:[.,]\d+)?)\s+'
            r'(\w+)\s+'
            r'(\d{5,6})\s+'
        )
        for m in re.finditer(bd_syringe_needle_pat, line):
            vol = float(m.group(1))
            gauge_num = m.group(2)
            diameter = parse_german_float(m.group(3))
            length = parse_german_float(m.group(4))
            color = m.group(5)
            prod_num = m.group(6)

            # Skip if color is actually a number (false positive)
            if color.isdigit():
                continue

            self._add_product(products, Product(
                catalog=catalog_id, page=page_num,
                product_line=product_line or "Unknown",
                size_ml=vol,
                gauge=f"{gauge_num}G",
                outer_diameter_mm=diameter,
                length_mm=length,
                color_code=color,
                has_safety_feature=is_safety,
                product_number=prod_num,
                luer_type=luer_type,
                raw_text=stripped[:150],
            ))

        if products:
            return products

        # 4. BD Plastipak syringe + needle (page 11 format with wall thickness)
        # Example: "1 ml 25 G 5/8" 0,50 16 dünnwandig orange 303175 120 / 960"
        bd_plastipak_needle_pat = (
            r'(\d+)\s*ml\s+'
            r'(?:[\w\-]+\s+)?'  # optional text like "für U-40 Insuline" or "Sub-Q" or "Test"
            r'(\d+)\s*G\s+'
            r'(?:\d+\s+)?[\d/]+"?\s+'
            r'(\d+[.,]\d+)\s+'
            r'(\d+(?:[.,]\d+)?)\s+'
            r'(regulär|dünnwandig)\s+'
            r'(\w+)\s+'
            r'(\d{5,6})\s+'
        )
        for m in re.finditer(bd_plastipak_needle_pat, line):
            vol = float(m.group(1))
            gauge_num = m.group(2)
            diameter = parse_german_float(m.group(3))
            length = parse_german_float(m.group(4))
            wall = 'regular' if 'regul' in m.group(5) else 'thin'
            color = m.group(6)
            prod_num = m.group(7)

            self._add_product(products, Product(
                catalog=catalog_id, page=page_num,
                product_line=product_line or "Unknown",
                size_ml=vol,
                gauge=f"{gauge_num}G",
                outer_diameter_mm=diameter,
                length_mm=length,
                wall_thickness=wall,
                color_code=color,
                has_safety_feature=is_safety,
                product_number=prod_num,
                luer_type=luer_type,
                raw_text=stripped[:150],
            ))

        if products:
            return products

        # 5. BD Plastipak with needle and stumpf grind (page 14)
        # Example: "50 ml 18 G 1" 1,2 25 dünnwandig stumpf 309744 60 / 120"
        bd_plastipak_stumpf_pat = (
            r'(\d+)\s*ml\s+'
            r'(\d+)\s*G\s+'
            r'(?:\d+\s+)?[\d/]+"?\s+'
            r'(\d+[.,]\d+)\s+'
            r'(\d+)\s+'
            r'dünnwandig\s+stumpf\s+'
            r'(\d{5,6})\s+'
        )
        for m in re.finditer(bd_plastipak_stumpf_pat, line):
            vol = float(m.group(1))
            gauge_num = m.group(2)
            diameter = parse_german_float(m.group(3))
            length = float(m.group(4))
            prod_num = m.group(5)

            self._add_product(products, Product(
                catalog=catalog_id, page=page_num,
                product_line=product_line or "Unknown",
                size_ml=vol,
                gauge=f"{gauge_num}G",
                outer_diameter_mm=diameter,
                length_mm=length,
                wall_thickness='thin',
                color_code='stumpf',
                has_safety_feature=is_safety,
                product_number=prod_num,
                luer_type=luer_type,
                raw_text=stripped[:150],
            ))

        if products:
            return products

        # 6. BD syringe-only pattern (Discardit, Emerald, Plastipak without needle)
        # Example: "2 ml zentrisch unterteilt in 0,1 ml 300928 100 / 3.000"
        # Example: "20 ml exzentrisch unterteilt in 1 ml 300613 120 / 480"
        bd_syringe_pat = (
            r'(\d+)\s*ml'
            r'(?:,\s*lichtgeschützt)?'
            r'(?:\s+\(aus\s+\w+\))?\s+'
            r'(?:BD\s+\w+[™®]?\s+)?'
            r'(zentrisch|exzentrisch|Luer|BD\s+Luer-Lok™)\s+'
            r'unterteilt\s+in\s+'
            r'(\d+[.,]?\d*)\s*ml\s+'
            r'(\d{5,6})\s+'
        )
        for m in re.finditer(bd_syringe_pat, line):
            vol_str = m.group(1)
            position = m.group(2)
            grad_str = m.group(3)
            prod_num = m.group(4)

            # Detect luer type from position field or product line
            lt = luer_type
            if 'Luer-Lok' in position or 'Luer-Lok' in product_line:
                lt = 'Luer Lock'
            elif 'Luer' in position or 'Luer' in product_line:
                lt = 'Luer'

            self._add_product(products, Product(
                catalog=catalog_id, page=page_num,
                product_line=product_line or "Unknown",
                size_ml=float(vol_str),
                luer_type=lt,
                product_number=prod_num,
                raw_text=stripped[:150],
            ))

        if products:
            return products

        # 7. BD Plastipak Luer-Lok syringe (page 13 format)
        # Example: "3 ml zentrisch unterteilt in 0,1 ml 309658 200 / 800"
        # Also: "50 ml, lichtgeschützt zentrisch unterteilt in 1 ml 300869 60 / 240"
        # This is covered by pattern 6 above.

        # 8. BD Oral syringe pattern
        # Example: "1 ml zentrisch unterteilt in 0,02 ml 305217 100 / 500*"
        # Already covered by pattern 6.

        # 9. BD Sub-Q / Test syringe with needle (page 11)
        # Example: "1 ml Sub-Q 26 G 1/2" 0,45 12,7 braun 305501 100 / 500"
        bd_subq_pat = (
            r'(\d+)\s*ml\s+'
            r'(?:Sub-Q|Test)\s+'
            r'(\d+)\s*G\s+'
            r'(?:\d+\s+)?[\d/]+"?\s+'
            r'(\d+[.,]\d+)\s+'
            r'(\d+(?:[.,]\d+)?)\s+'
            r'(\w+)\s+'
            r'(\d{5,6})\s+'
        )
        for m in re.finditer(bd_subq_pat, line):
            vol = float(m.group(1))
            gauge_num = m.group(2)
            diameter = parse_german_float(m.group(3))
            length = parse_german_float(m.group(4))
            color = m.group(5)
            prod_num = m.group(6)

            self._add_product(products, Product(
                catalog=catalog_id, page=page_num,
                product_line=product_line or "Unknown",
                size_ml=vol,
                gauge=f"{gauge_num}G",
                outer_diameter_mm=diameter,
                length_mm=length,
                color_code=color,
                product_number=prod_num,
                raw_text=stripped[:150],
            ))

        if products:
            return products

        # 10. BD Catheter tip syringe (page 15)
        # Example: "50 ml zentrisch unterteilt in 1 ml 300867 60 / 240"
        # Already covered by pattern 6.

        # 11. BD Convenience Pack
        # Example: "20 ml zentrisch unterteilt in 1 ml 302237 25 4 x 25 / 100*"
        # Already covered by pattern 6.

        # === B.BRAUN CATALOG PATTERNS ===

        # 12. Sterican® standard needles (pages 25-26)
        # Format: "Sterican® 30 G x 1/2 " 0,30 mm x 12 mm 0,15 mm 4656300B 18746295"
        # Also: "Sterican® 27 G x 1 " 0,40 mm x 25 mm 0,21 mm Langschliff 40 x 100 Stück 9186174B 18746349"
        # Lines can contain TWO products side by side
        sterican_pat = (
            r'Sterican®\s+'
            r'(\d+)\s*G\s+x\s+'
            r'(?:\d+\s+)?[\d/]+\s*"\s+'  # inch size with unicode fracs normalized
            r'(\d+[.,]\d+)\s*mm\s+x\s+'  # outer diameter mm
            r'(\d+)\s*mm\s+'              # length mm
            r'(\d+[.,]\d+)\s*mm'          # inner diameter mm
            r'.*?'                         # optional grind type, VE info
            r'(\d{7}[A-Z])\s+'            # article number (7 digits + letter)
            r'(\d{8})'                     # PZN (8 digits)
        )
        for m in re.finditer(sterican_pat, line):
            gauge_num = m.group(1)
            od = parse_german_float(m.group(2))
            length = float(m.group(3))
            inner_d = parse_german_float(m.group(4))
            art_num = m.group(5)
            pzn = m.group(6)

            self._add_product(products, Product(
                catalog=catalog_id, page=page_num,
                product_line="Sterican®",
                gauge=f"{gauge_num}G",
                outer_diameter_mm=od,
                length_mm=length,
                inner_diameter_mm=inner_d,
                article_number=art_num,
                pzn=pzn,
                raw_text=m.group(0)[:150],
            ))

        if products:
            return products

        # 13. Sterican® needles without PZN (some on page 25 lack it)
        # Format: "Sterican® 30 G x 1/2 " 0,30 mm x 12 mm 0,15 mm 4656300B 18746295"
        # Already covered above. Try without PZN:
        sterican_no_pzn_pat = (
            r'Sterican®\s+'
            r'(\d+)\s*G\s+x\s+'
            r'(?:\d+\s+)?[\d/]+\s*"\s+'
            r'(\d+[.,]\d+)\s*mm\s+x\s+'
            r'(\d+)\s*mm\s+'
            r'(\d+[.,]\d+)\s*mm'
            r'.*?'
            r'(\d{7}[A-Z])\b'
        )
        for m in re.finditer(sterican_no_pzn_pat, line):
            gauge_num = m.group(1)
            od = parse_german_float(m.group(2))
            length = float(m.group(3))
            inner_d = parse_german_float(m.group(4))
            art_num = m.group(5)

            self._add_product(products, Product(
                catalog=catalog_id, page=page_num,
                product_line="Sterican®",
                gauge=f"{gauge_num}G",
                outer_diameter_mm=od,
                length_mm=length,
                inner_diameter_mm=inner_d,
                article_number=art_num,
                raw_text=m.group(0)[:150],
            ))

        if products:
            return products

        # 14. Sterican® Safety needles (page 28)
        # Format: "30 G x 1/2 " 0,30 x 13 mm 0,18 mm 4670002S-01 13353705 03.99.99.1032"
        # Note: No "Sterican®" prefix, diameter has "0,30 x 13 mm" format (no "mm" after OD)
        # Also "Sicherheitsgerät" prefix on some lines
        sterican_safety_pat = (
            r'(?:Sicherheitsgerät\s+)?'
            r'(\d+)\s*G\s+x\s+'
            r'(?:\d+\s+)?[\d/]+\s*"\s+'
            r'(\d+[.,]\d+)\s+x\s+'    # OD (no "mm" after)
            r'(\d+)\s*mm\s+'           # length mm
            r'(\d+[.,]\d+)\s*mm'       # inner diameter mm
            r'\s+.*?'
            r'(\d{7}[A-Z]-\d{2})\s+'  # article number with S-01 suffix
            r'(\d{8})'                  # PZN
        )
        if 'Safety' in product_line or 'Sicherheit' in product_line or 'Schutz' in product_line:
            for m in re.finditer(sterican_safety_pat, line):
                gauge_num = m.group(1)
                od = parse_german_float(m.group(2))
                length = float(m.group(3))
                inner_d = parse_german_float(m.group(4))
                art_num = m.group(5)
                pzn = m.group(6)

                self._add_product(products, Product(
                    catalog=catalog_id, page=page_num,
                    product_line="Sterican® Safety",
                    gauge=f"{gauge_num}G",
                    outer_diameter_mm=od,
                    length_mm=length,
                    inner_diameter_mm=inner_d,
                    has_safety_feature=True,
                    article_number=art_num,
                    pzn=pzn,
                    raw_text=m.group(0)[:150],
                ))

        if products:
            return products

        # 15. B.Braun special indication needles (page 27)
        # Format: "21 G x 3 1/8 " 0,8 x 80 mm 0,57 mm Langschliff 10 x 100 Stück 4665465 05466559 03.99.99.1010"
        # No "Sterican®" prefix, 7-digit article number (no letter suffix)
        braun_special_needle_pat = (
            r'(\d+)\s*G\s+x\s+'
            r'(?:\d+\s+)?[\d/]+\s*"\s+'
            r'(\d+[.,]\d+)\s+x\s+'
            r'(\d+)\s*mm\s+'
            r'(\d+[.,]\d+)\s*mm'
            r'.*?'
            r'(\d{7})\s+'
            r'(\d{8})'
        )
        # Only try on needle-context pages
        if 'Sterican' in product_line or 'Einmalkanüle' in product_line:
            for m in re.finditer(braun_special_needle_pat, line):
                gauge_num = m.group(1)
                od = parse_german_float(m.group(2))
                length = float(m.group(3))
                inner_d = parse_german_float(m.group(4))
                art_num = m.group(5)
                pzn = m.group(6)

                self._add_product(products, Product(
                    catalog=catalog_id, page=page_num,
                    product_line=product_line or "Sterican®",
                    gauge=f"{gauge_num}G",
                    outer_diameter_mm=od,
                    length_mm=length,
                    inner_diameter_mm=inner_d,
                    article_number=art_num,
                    pzn=pzn,
                    raw_text=m.group(0)[:150],
                ))

        if products:
            return products

        # 16. Sterican® MIX blunt draw-up needles (page 33)
        # Format: "Sterican® MIX 18 G x 1 1/2 " 1,2 x 40 mm Stumpf 90° 40 x 100 Stück 4038088B 18746734"
        sterican_mix_pat = (
            r'Sterican®\s+MIX\s+'
            r'(\d+)\s*G\s+x\s+'
            r'(?:\d+\s+)?[\d/]+\s*"\s+'
            r'(\d+[.,]\d+)\s+x\s+'
            r'(\d+)\s*mm'
            r'.*?'
            r'(\d{7}[A-Z])\s+'
            r'(\d{8})'
        )
        for m in re.finditer(sterican_mix_pat, line):
            gauge_num = m.group(1)
            od = parse_german_float(m.group(2))
            length = float(m.group(3))
            art_num = m.group(4)
            pzn = m.group(5)

            self._add_product(products, Product(
                catalog=catalog_id, page=page_num,
                product_line="Sterican® MIX",
                gauge=f"{gauge_num}G",
                outer_diameter_mm=od,
                length_mm=length,
                article_number=art_num,
                pzn=pzn,
                raw_text=m.group(0)[:150],
            ))

        if products:
            return products

        # 17. Sterican® Stumpf dental needles (page 37)
        # Format: "21 G 0,80 x 22 mm 0,58 mm 9180109B 18746728"
        # Note: No "x" and no inch size, just "G" then diameter x length
        sterican_stumpf_pat = (
            r'(\d+)\s*G\s+'
            r'(\d+[.,]\d+)\s+x\s+'
            r'(\d+)\s*mm\s+'
            r'(\d+[.,]\d+)\s*mm'
            r'.*?'
            r'(\d{7}[A-Z])\s+'
            r'(\d{8})'
        )
        if 'Stumpf' in product_line or 'Stumpf' in line:
            for m in re.finditer(sterican_stumpf_pat, line):
                gauge_num = m.group(1)
                od = parse_german_float(m.group(2))
                length = float(m.group(3))
                inner_d = parse_german_float(m.group(4))
                art_num = m.group(5)
                pzn = m.group(6)

                self._add_product(products, Product(
                    catalog=catalog_id, page=page_num,
                    product_line="Sterican® Stumpf",
                    gauge=f"{gauge_num}G",
                    outer_diameter_mm=od,
                    length_mm=length,
                    inner_diameter_mm=inner_d,
                    article_number=art_num,
                    pzn=pzn,
                    raw_text=m.group(0)[:150],
                ))

        if products:
            return products

        # 18. Sterifix® filter needles (pages 35-36)
        # Format: "19 G x 25 mm 1,1 x 25 mm Kurzschliff 4 x 50 Stück 4550404 06867013 03.99.99.1026"
        # Also: "19 G x 25 mm 1,1 x 25 mm Kurzschliff 4 x 50 Stück 4550404N 13746439 03.99.99.1026"
        sterifix_pat = (
            r'(\d+)\s*G\s+x\s+'
            r'(\d+)\s*mm\s+'
            r'(\d+[.,]\d+)\s+x\s+'
            r'(\d+)\s*mm'
            r'.*?'
            r'(\d{7}[A-Z]?)\s+'
            r'(\d{8})'
        )
        if 'Sterifix' in product_line or 'Filterkanüle' in product_line:
            for m in re.finditer(sterifix_pat, line):
                gauge_num = m.group(1)
                length = float(m.group(2))
                od = parse_german_float(m.group(3))
                length2 = float(m.group(4))
                art_num = m.group(5)
                pzn = m.group(6)

                self._add_product(products, Product(
                    catalog=catalog_id, page=page_num,
                    product_line="Sterifix®",
                    gauge=f"{gauge_num}G",
                    outer_diameter_mm=od,
                    length_mm=length2,
                    article_number=art_num,
                    pzn=pzn,
                    raw_text=m.group(0)[:150],
                ))

        if products:
            return products

        # 19. Omnican® fine pen needles (page 23)
        # Format: "Omnican® fine 32 G x 4 mm 0,23 mm 932G04S-41 15373669"
        omnican_fine_pat = (
            r'Omnican®\s+fine\s+'
            r'(\d+)\s*G\s+x\s+'
            r'(\d+)\s*mm\s+'
            r'(\d+[.,]\d+)\s*mm\s+'
            r'([\w-]{8,12})\s+'
            r'(\d{8})'
        )
        for m in re.finditer(omnican_fine_pat, line):
            gauge_num = m.group(1)
            length = float(m.group(2))
            od = parse_german_float(m.group(3))
            art_num = m.group(4)
            pzn = m.group(5)

            self._add_product(products, Product(
                catalog=catalog_id, page=page_num,
                product_line="Omnican® fine",
                gauge=f"{gauge_num}G",
                outer_diameter_mm=od,
                length_mm=length,
                article_number=art_num,
                pzn=pzn,
                raw_text=m.group(0)[:150],
            ))

        if products:
            return products

        # 20. B.Braun syringe pattern (Injekt, Omnifix, etc.)
        # Format: "Zentrisch 0,1 ml 25 x 100 Stück 4606027V 02057895"
        # Format: "Exzentrisch 0,2 ml 20 x 100 Stück 4606051V 02057903"
        # Also: "2 ml, nutzbar bis 3 ml Zentrisch 0,1 ml 25 x 100 Stück 4606027V 02057895 ..."
        braun_syringe_pat = (
            r'(?:Zentrisch|Exzentrisch)\s+'
            r'(\d+[.,]\d+)\s*ml\s+'
            r'.*?'
            r'([A-Z0-9]{7,10})\s+'
            r'(\d{8})'
        )
        for m in re.finditer(braun_syringe_pat, line):
            volume = parse_german_float(m.group(1))
            art_num = m.group(2)
            pzn = m.group(3)

            self._add_product(products, Product(
                catalog=catalog_id, page=page_num,
                product_line=product_line or "Unknown",
                size_ml=volume,
                luer_type=luer_type,
                article_number=art_num,
                pzn=pzn,
                raw_text=stripped[:150],
            ))

        if products:
            return products

        # 21. B.Braun Omnifix NRFit syringe (page 17) - different column order: PZN before Art.-Nr.
        # Format: "1 ml Zentrisch 0.010 ml 100 Stück 12657722 9164001"
        # Format: "3 ml Zentrisch 0.1 ml 100 Stück 12657739 4616003"
        # Note: The PZN comes before the Art.-Nr. here
        nrfit_pat = (
            r'(\d+)\s*ml\s+'
            r'(?:Zentrisch|Exzentrisch)\s+'
            r'(\d+[.,]\d+)\s*ml\s+'
            r'(\d+)\s+Stück\s+'
            r'(\d{8})\s+'
            r'(\d{7})'
        )
        for m in re.finditer(nrfit_pat, line):
            volume = float(m.group(1))
            art_pzn = m.group(4)  # This is actually the PZN
            art_num = m.group(5)  # This is the Art.-Nr. (shorter)

            self._add_product(products, Product(
                catalog=catalog_id, page=page_num,
                product_line=product_line or "Unknown",
                size_ml=volume,
                luer_type=luer_type,
                article_number=art_num,
                pzn=art_pzn,
                raw_text=stripped[:150],
            ))

        if products:
            return products

        # 22. Omnican® insulin syringes (page 22)
        # Format: "0,30 x 8 mm Insulin U-100 mit Skaleneinteilung 1 I.E. 9151117S 00465420"
        omnican_insulin_pat = (
            r'(\d+[.,]\d+)\s+x\s+'
            r'(\d+)\s*mm\s+'
            r'Insulin\s+U-100.*?'
            r'(\d{7}[A-Z])\s+'
            r'(\d{8})'
        )
        if 'Omnican' in product_line or 'Insulin' in product_line or 'Omnican' in line:
            for m in re.finditer(omnican_insulin_pat, line):
                od = parse_german_float(m.group(1))
                length = float(m.group(2))
                art_num = m.group(3)
                pzn = m.group(4)

                # Derive gauge from outer diameter
                gauge = None
                for g, d in self.gauge_to_mm.items():
                    if abs(d - od) < 0.02:
                        gauge = g
                        break

                self._add_product(products, Product(
                    catalog=catalog_id, page=page_num,
                    product_line=product_line or "Omnican®",
                    gauge=gauge,
                    outer_diameter_mm=od,
                    length_mm=length,
                    size_ml=1.0,  # All Omnican insulin are 1ml
                    article_number=art_num,
                    pzn=pzn,
                    raw_text=m.group(0)[:150],
                ))

        if products:
            return products

        # 23. Omnifix® insulin syringe without needle (page 21)
        # Format: "- Insulin U-100 mit Skaleneinteilung 2 I.E. 9161708V 03570519"
        # And: "0,45 x 12 mm Insulin U-100 mit Skaleneinteilung 2 I.E. 9161376V 01349035"
        omnifix_insulin_pat = (
            r'Insulin\s+U-100\s+mit\s+Skaleneinteilung\s+\d+\s+I\.E\.\s+'
            r'(\d{7}[A-Z])\s+'
            r'(\d{8})'
        )
        if 'Omnifix' in product_line or 'Insulin' in product_line:
            for m in re.finditer(omnifix_insulin_pat, line):
                art_num = m.group(1)
                pzn = m.group(2)

                # Try to extract needle info from before the match
                prefix = line[:m.start()]
                needle_match = re.search(r'(\d+[.,]\d+)\s+x\s+(\d+)\s*mm', prefix)
                gauge = None
                od = None
                length = None
                if needle_match:
                    od = parse_german_float(needle_match.group(1))
                    length = float(needle_match.group(2))
                    for g, d in self.gauge_to_mm.items():
                        if abs(d - od) < 0.02:
                            gauge = g
                            break

                self._add_product(products, Product(
                    catalog=catalog_id, page=page_num,
                    product_line=product_line or "Omnifix®",
                    gauge=gauge,
                    outer_diameter_mm=od,
                    length_mm=length,
                    size_ml=1.0,
                    article_number=art_num,
                    pzn=pzn,
                    luer_type='Luer',
                    raw_text=m.group(0)[:150],
                ))

        if products:
            return products

        # 24. Original Perfusor® syringes (page 15)
        # Format: "20 ml Ohne Aspirationskanüle 400 Stück 8728615 08722827 03.29.01.2013"
        # Format: "50 ml Mit Aspirationskanüle (14 G, 30 mm) 100 Stück 8728844F-06 14327265 -"
        perfusor_pat = (
            r'(\d+)\s*ml\s+'
            r'(Ohne|Mit)\s+'
            r'.*?'
            r'(\d+)\s+Stück\s+'
            r'(\S{7,12})\s+'
            r'(\d{8})'
        )
        if 'Perfusor' in product_line:
            for m in re.finditer(perfusor_pat, line):
                vol = float(m.group(1))
                art_num = m.group(4)
                pzn = m.group(5)

                self._add_product(products, Product(
                    catalog=catalog_id, page=page_num,
                    product_line=product_line or "Original Perfusor®",
                    size_ml=vol,
                    luer_type='Luer Lock',
                    article_number=art_num,
                    pzn=pzn,
                    raw_text=stripped[:150],
                ))

        if products:
            return products

        # 25. Exadoral® oral syringes (page 19)
        # Format: "1 ml 0,01 ml 18 x 100 Stück 4608661 10193218 03.29.01.1038"
        exadoral_pat = (
            r'(\d+)\s*ml\s+'
            r'(?:Oraler\s+Ansatz,\s+zentrisch\s+)?'
            r'(\d+[.,]\d+)\s*ml\s+'
            r'\d+\s+x\s+\d+\s+Stück\s+'
            r'(\d{7})\s+'
            r'(\d{8})'
        )
        if 'Exadoral' in product_line or 'Oral' in product_line:
            for m in re.finditer(exadoral_pat, line):
                vol = float(m.group(1))
                art_num = m.group(3)
                pzn = m.group(4)

                self._add_product(products, Product(
                    catalog=catalog_id, page=page_num,
                    product_line=product_line or "Exadoral®",
                    size_ml=vol,
                    article_number=art_num,
                    pzn=pzn,
                    raw_text=stripped[:150],
                ))

        if products:
            return products

        # 26. SOL-M™ 100ml catheter syringe (page 14)
        # Format: "100 ml Zentrisch 2 ml 2 x 30 Stück 180100CT 17840419 -"
        solm_pat = (
            r'(\d+)\s*ml\s+Zentrisch\s+'
            r'(\d+)\s*ml\s+'
            r'\d+\s+x\s+\d+\s+Stück\s+'
            r'(\S{7,10})\s+'
            r'(\d{8})'
        )
        if 'SOL-M' in product_line:
            for m in re.finditer(solm_pat, line):
                vol = float(m.group(1))
                art_num = m.group(3)
                pzn = m.group(4)

                self._add_product(products, Product(
                    catalog=catalog_id, page=page_num,
                    product_line="SOL-M™",
                    size_ml=vol,
                    article_number=art_num,
                    pzn=pzn,
                    raw_text=stripped[:150],
                ))

        if products:
            return products

        # 27. B.Braun Solofix® Safety lancets (page 24)
        # Format: "Solofix® Safety Fine 1,5 mm 6183010DE 09042230"
        solofix_pat = (
            r'Solofix®\s+Safety\s+'
            r'(\w+)\s+'
            r'(\d+[.,]\d+)\s*mm\s+'
            r'(\w{8,12})\s+'
            r'(\d{8})'
        )
        for m in re.finditer(solofix_pat, line):
            variant = m.group(1)
            depth = parse_german_float(m.group(2))
            art_num = m.group(3)
            pzn = m.group(4)

            self._add_product(products, Product(
                catalog=catalog_id, page=page_num,
                product_line=f"Solofix® Safety {variant}",
                length_mm=depth,
                article_number=art_num,
                pzn=pzn,
                raw_text=m.group(0)[:150],
            ))

        if products:
            return products

        # === PZN ENRICHMENT FOR BD CATALOG (pages 19-21) ===
        # Format: "305771 BD ECLIPSE SICHER K30G 1/2 100 ST 05012172"
        # We match product_number -> PZN from these reference pages
        # This is handled in a post-processing step rather than here.

        return products

    def _detect_luer_type(self, product_line: str) -> Optional[str]:
        """Detect Luer type from product line string."""
        if 'Luer-Lok' in product_line or 'Luer Lock' in product_line or 'Luer-Lock' in product_line:
            return 'Luer Lock'
        elif 'Luer' in product_line:
            return 'Luer'
        return None

    def enrich_with_pzn(self, products: List[Product], pdf_path: str):
        """Enrich products with PZN numbers from the BD PZN reference pages."""
        pzn_map = {}

        with pdfplumber.open(pdf_path) as pdf:
            for page_num in range(len(pdf.pages)):
                page = pdf.pages[page_num]
                text = page.extract_text()
                if not text or 'Pharmazentralnummern' not in text:
                    continue

                text = normalize_text(text)
                # Pattern: product_number, description, quantity, PZN
                for m in re.finditer(r'^(\d{5,6})\s+.+?\s+(\d{8})\s*$', text, re.MULTILINE):
                    prod_num = m.group(1)
                    pzn = m.group(2)
                    pzn_map[prod_num] = pzn

        # Enrich products that have product_number but no PZN
        for p in products:
            if p.product_number and not p.pzn and p.product_number in pzn_map:
                p.pzn = pzn_map[p.product_number]


def main():
    """Extract products from both catalogs"""
    extractor = FinalPDFExtractor()

    print("="*80)
    print("FINAL PRODUCT EXTRACTION (Improved)")
    print("="*80)

    # Extract from both catalogs
    print("\nExtracting from catalog 01 (B.Braun)...")
    products_01 = extractor.extract_from_pdf("product_catalog_01.pdf", "catalog_01")
    print(f"Found {len(products_01)} products")

    print("\nExtracting from catalog 02 (BD)...")
    products_02 = extractor.extract_from_pdf("product_catalog_02.pdf", "catalog_02")
    print(f"Found {len(products_02)} products")

    # Enrich BD products with PZN
    print("\nEnriching BD products with PZN numbers...")
    extractor.enrich_with_pzn(products_02, "product_catalog_02.pdf")
    enriched = sum(1 for p in products_02 if p.pzn)
    print(f"  {enriched} products now have PZN numbers")

    # Convert to DataFrames
    df1 = pd.DataFrame([p.to_dict() for p in products_01])
    df2 = pd.DataFrame([p.to_dict() for p in products_02])

    # Save to CSV
    df1.to_csv("final_catalog_01.csv", index=False)
    df2.to_csv("final_catalog_02.csv", index=False)

    print("\n" + "="*80)
    print(f"CATALOG 01 (B.Braun) - {len(products_01)} Products")
    print("="*80)
    if not df1.empty:
        cols = ['product_line', 'gauge', 'size_ml', 'length_mm', 'outer_diameter_mm', 'luer_type', 'article_number', 'pzn']
        cols = [c for c in cols if c in df1.columns]
        print(df1[cols].to_string())
    else:
        print("No products extracted!")

    print("\n" + "="*80)
    print(f"CATALOG 02 (BD) - {len(products_02)} Products")
    print("="*80)
    if not df2.empty:
        cols = ['product_line', 'gauge', 'size_ml', 'length_mm', 'outer_diameter_mm', 'color_code', 'wall_thickness', 'product_number', 'pzn']
        cols = [c for c in cols if c in df2.columns]
        print(df2[cols].to_string())
    else:
        print("No products extracted!")

    # Save to JSON
    with open("final_catalog_01.json", "w", encoding="utf-8") as f:
        json.dump([p.to_dict() for p in products_01], f, indent=2, ensure_ascii=False)

    with open("final_catalog_02.json", "w", encoding="utf-8") as f:
        json.dump([p.to_dict() for p in products_02], f, indent=2, ensure_ascii=False)

    # Print summary by product line
    print("\n" + "="*80)
    print("EXTRACTION SUMMARY")
    print("="*80)
    for label, df in [("Catalog 01 (B.Braun)", df1), ("Catalog 02 (BD)", df2)]:
        if not df.empty:
            print(f"\n{label}:")
            for pl, count in df['product_line'].value_counts().items():
                print(f"  {pl}: {count} products")

    print("\n" + "="*80)
    print("Extraction complete!")
    print("Saved to final_catalog_01.csv/json and final_catalog_02.csv/json")
    print("="*80)


if __name__ == "__main__":
    main()
