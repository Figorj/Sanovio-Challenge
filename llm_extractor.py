#!/usr/bin/env python3
"""
LLM-based Product Extractor - Works with any PDF catalog.

Instead of hardcoded regex patterns, this sends PDF page text to an LLM
and asks it to extract structured product data. This makes the pipeline
generic: it can handle catalogs from any manufacturer without code changes.

Usage:
    from llm_extractor import LLMProductExtractor
    extractor = LLMProductExtractor(provider="anthropic")
    products = extractor.extract_from_pdf("catalog.pdf", "my_catalog")
"""
import json
import re
import pdfplumber
from typing import List, Optional
from final_extractor import Product, normalize_text
from ai_matcher import AnthropicProvider, OpenAIProvider, LLMProvider


EXTRACTION_SYSTEM_PROMPT = """You are a medical product catalog data extraction expert.
Your job is to extract structured product information from catalog pages.

For each product you find on the page, extract these fields:
- product_line: The brand or product family name (e.g. "BD Microlance™", "Sterican®")
- size_ml: Syringe volume in ml as a number. null if not a syringe or not specified.
- gauge: Needle gauge like "21G", "30G". null if not a needle.
- length_mm: Needle length in mm as a number. null if not applicable.
- outer_diameter_mm: Outer diameter in mm as a number. null if not specified.
- inner_diameter_mm: Inner diameter in mm as a number. null if not specified.
- wall_thickness: "regular" or "thin" if specified, else null.
- luer_type: "Luer" or "Luer Lock" if specified, else null.
- color_code: Color name if specified, else null.
- has_safety_feature: true if this is a safety product, false otherwise.
- article_number: Manufacturer article/catalog/reference number. null if not found.
- pzn: PZN (Pharmazentralnummer) if present - an 8-digit German pharmacy code. null if not found.
- product_number: Any other product/catalog number distinct from article_number. null if not found.

RULES:
1. Extract EVERY product listed on the page. A single line/row in a table is typically one product.
2. Convert German decimal commas to dots (e.g. "0,8" -> 0.8).
3. Convert Unicode fractions to decimals (e.g. ½ -> 0.5).
4. For gauge, always use the format "XXG" (e.g. "21G", "30G").
5. Do NOT extract header rows, column labels, or non-product text.
6. If a page has no products (e.g. it's a cover page or marketing text), return an empty array.
7. Be thorough - do not skip products. Every distinct item with its own article/product number is a separate product.

Respond with ONLY a valid JSON array. No markdown fences, no commentary."""


BATCH_SIZE = 3  # pages per LLM call


class LLMProductExtractor:
    """Extract products from any PDF catalog using an LLM."""

    def __init__(
        self,
        provider: str = "anthropic",
        model: Optional[str] = None,
        batch_size: int = BATCH_SIZE,
    ):
        self.batch_size = batch_size
        self.provider = self._init_provider(provider, model)
        self._seen_articles: set = set()

    @staticmethod
    def _init_provider(provider_name: str, model: Optional[str]) -> LLMProvider:
        if provider_name == "anthropic":
            return AnthropicProvider(model=model or "claude-sonnet-4-20250514")
        elif provider_name == "openai":
            return OpenAIProvider(model=model or "gpt-4o")
        else:
            raise ValueError(f"Unknown provider '{provider_name}'. Use 'anthropic' or 'openai'.")

    def extract_from_pdf(self, pdf_path: str, catalog_id: str) -> List[Product]:
        """Extract all products from a PDF by processing pages in batches."""
        page_texts = self._extract_page_texts(pdf_path)
        print(f"   Read {len(page_texts)} pages from {pdf_path}")

        products: List[Product] = []
        self._seen_articles = set()

        # Process pages in batches
        for batch_start in range(0, len(page_texts), self.batch_size):
            batch_end = min(batch_start + self.batch_size, len(page_texts))
            batch = page_texts[batch_start:batch_end]
            page_range = f"{batch_start + 1}-{batch_end}"
            print(f"   Processing pages {page_range}...")

            batch_text = "\n\n".join(batch)
            user_prompt = (
                f"Extract all products from the following catalog pages.\n\n"
                f"{batch_text}\n\n"
                f"Return ONLY a JSON array of products."
            )

            try:
                response = self.provider.complete(EXTRACTION_SYSTEM_PROMPT, user_prompt)
                batch_products = self._parse_response(response, catalog_id, batch_start + 1)
                products.extend(batch_products)
                print(f"   -> Found {len(batch_products)} products on pages {page_range}")
            except Exception as e:
                print(f"   WARNING: Failed on pages {page_range}: {e}")

        print(f"   Total: {len(products)} products extracted from {pdf_path}")
        return products

    @staticmethod
    def _extract_page_texts(pdf_path: str) -> List[str]:
        """Extract text from each page, with page markers."""
        pages = []
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, 1):
                text = page.extract_text()
                if text:
                    text = normalize_text(text)
                    pages.append(f"--- PAGE {i} ---\n{text}")
                else:
                    pages.append(f"--- PAGE {i} ---\n(empty page)")
        return pages

    def _parse_response(self, response_text: str, catalog_id: str, first_page: int) -> List[Product]:
        """Parse LLM JSON response into Product objects."""
        cleaned = response_text.strip()

        # Strip markdown code fences if present
        if cleaned.startswith("```"):
            first_newline = cleaned.index("\n")
            cleaned = cleaned[first_newline + 1:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

        try:
            items = json.loads(cleaned)
        except json.JSONDecodeError:
            # Fallback: try to find a JSON array in the response
            match = re.search(r'\[.*\]', cleaned, re.DOTALL)
            if match:
                try:
                    items = json.loads(match.group())
                except json.JSONDecodeError:
                    return []
            else:
                return []

        if not isinstance(items, list):
            return []

        products: List[Product] = []
        for item in items:
            if not isinstance(item, dict):
                continue

            art = item.get("article_number")
            pn = item.get("product_number")
            # Deduplicate by article_number or product_number
            dedup_key = str(art) if art else str(pn) if pn else None
            if dedup_key and dedup_key in self._seen_articles:
                continue
            if dedup_key:
                self._seen_articles.add(dedup_key)

            product = Product(
                catalog=catalog_id,
                page=first_page,
                product_line=str(item.get("product_line") or "Unknown"),
                size_ml=self._to_float(item.get("size_ml")),
                gauge=self._normalize_gauge(item.get("gauge")),
                length_mm=self._to_float(item.get("length_mm")),
                outer_diameter_mm=self._to_float(item.get("outer_diameter_mm")),
                inner_diameter_mm=self._to_float(item.get("inner_diameter_mm")),
                wall_thickness=item.get("wall_thickness"),
                luer_type=item.get("luer_type"),
                color_code=item.get("color_code"),
                has_safety_feature=bool(item.get("has_safety_feature", False)),
                article_number=str(art) if art else None,
                pzn=str(item.get("pzn")) if item.get("pzn") else None,
                product_number=str(pn) if pn else None,
                raw_text=json.dumps(item, ensure_ascii=False)[:150],
            )
            products.append(product)

        return products

    @staticmethod
    def _to_float(val) -> Optional[float]:
        if val is None:
            return None
        try:
            return float(val)
        except (ValueError, TypeError):
            # Handle German comma decimals that the LLM might not convert
            if isinstance(val, str):
                try:
                    return float(val.replace(",", "."))
                except ValueError:
                    pass
            return None

    @staticmethod
    def _normalize_gauge(val) -> Optional[str]:
        if val is None:
            return None
        val = str(val).strip().upper()
        # Ensure it ends with G and has a number
        match = re.match(r'(\d+)\s*G?$', val)
        if match:
            return f"{match.group(1)}G"
        # Already in correct format like "21G"
        if re.match(r'\d+G$', val):
            return val
        return val


def main():
    """Standalone test: extract from both catalogs."""
    import sys

    provider = "anthropic"
    if len(sys.argv) > 1:
        provider = sys.argv[1]

    extractor = LLMProductExtractor(provider=provider)

    for pdf, catalog_id in [
        ("product_catalog_01.pdf", "catalog_01"),
        ("product_catalog_02.pdf", "catalog_02"),
    ]:
        print(f"\nExtracting from {pdf}...")
        products = extractor.extract_from_pdf(pdf, catalog_id)
        print(f"\n{'='*60}")
        print(f"  {catalog_id}: {len(products)} products")
        for p in products[:5]:
            print(f"    {p.product_line} | {p.gauge or ''} | {p.size_ml or ''} ml | art={p.article_number}")
        if len(products) > 5:
            print(f"    ... and {len(products) - 5} more")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
