#!/usr/bin/env python3
"""
AI/LLM-based Product Matcher

Uses Claude or GPT to analyze raw PDF text from both catalogs
and find matching products directly.
"""
import os
import sys
import json
import re
import pdfplumber
from typing import List, Optional
from product_matcher import Match


# ─── Provider Abstraction ───

class LLMProvider:
    """Abstract base for LLM providers."""
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError


class AnthropicProvider(LLMProvider):
    """Anthropic Claude provider."""
    def __init__(self, model: str = "claude-sonnet-4-20250514"):
        try:
            import anthropic
        except ImportError:
            print("Error: The 'anthropic' package is required for AI mode with Anthropic.")
            print("Install it with: pip install anthropic")
            sys.exit(1)

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            print("Error: ANTHROPIC_API_KEY environment variable is not set.")
            print("Set it with: export ANTHROPIC_API_KEY='your-key-here'")
            sys.exit(1)

        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=16384,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}]
        )
        return response.content[0].text


class OpenAIProvider(LLMProvider):
    """OpenAI GPT provider."""
    def __init__(self, model: str = "gpt-4o"):
        try:
            import openai
        except ImportError:
            print("Error: The 'openai' package is required for AI mode with OpenAI.")
            print("Install it with: pip install openai")
            sys.exit(1)

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("Error: OPENAI_API_KEY environment variable is not set.")
            print("Set it with: export OPENAI_API_KEY='your-key-here'")
            sys.exit(1)

        self.client = openai.OpenAI(api_key=api_key)
        self.model = model

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=16384,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        )
        return response.choices[0].message.content


# ─── PDF Text Extraction ───

def extract_pdf_text(pdf_path: str) -> str:
    """Extract all text from a PDF using pdfplumber."""
    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            text = page.extract_text()
            if text:
                pages_text.append(f"--- PAGE {i} ---\n{text}")
    return "\n\n".join(pages_text)


# ─── Prompt Construction ───

SYSTEM_PROMPT = """You are a product catalog matching expert. Your job is to analyze two product catalogs and find equivalent or matching products between them.

The catalogs can contain any type of product (medical devices, consumables, equipment, etc.). You must identify the product categories present and apply the appropriate matching criteria for each.

MATCHING RULES:
1. Only match products that serve the same purpose and belong to the same product category.
2. First, identify what categories of products are in each catalog (e.g. needles, syringes, bandages, gloves, catheters, instruments, etc.).
3. Apply category-appropriate matching criteria. Examples:
   - Needles: gauge (G), length (mm), outer diameter (mm) must be identical or very close.
   - Syringes: volume (ml) and connection type (Luer vs Luer Lock) must match.
   - Bandages/dressings: size, material, and intended use must match.
   - Gloves: size, material (nitrile, latex, vinyl), and powdered/powder-free must match.
   - Catheters: French size, length, and type must match.
   - General consumables: match by function, size, and key specifications.
4. Safety variants should preferably match with other safety variants, but can match standard versions at lower confidence.
5. Assign a confidence score from 0.0 to 1.0:
   - >= 0.9: All key specs match exactly, same category and purpose.
   - 0.7-0.89: Key specs match but minor differences (color, packaging, variant).
   - 0.5-0.69: Same category but notable spec differences.
   - < 0.5: Weak match, only partial overlap.
6. For each match, explain WHY these products match and note any differences.
7. Extract product identifiers from each catalog. Look for:
   - Article numbers / catalog numbers / reference numbers (any alphanumeric code that identifies the product).
   - PZN numbers (8-digit German pharmacy codes) if present.
   - Any other product or order numbers.

You MUST respond with ONLY a valid JSON array. No markdown, no commentary, no code fences. Just the raw JSON array.

Each element in the array must be an object with exactly these fields:
{
  "productA_article": "article/catalog number from Catalog A, or empty string",
  "productA_pzn": "PZN from Catalog A if present, or empty string",
  "productA_product_number": "other product number from Catalog A, or empty string",
  "productA_line": "product line / brand name from Catalog A",
  "productB_article": "article/catalog number from Catalog B, or empty string",
  "productB_pzn": "PZN from Catalog B if present, or empty string",
  "productB_product_number": "other product number from Catalog B, or empty string",
  "productB_line": "product line / brand name from Catalog B",
  "confidence": 0.85,
  "explanation": "why these products match, including category and key specs compared"
}

Include EVERY reasonable match with confidence >= 0.4. A single product from one catalog can match multiple products from the other catalog."""


def build_user_prompt(text_a: str, text_b: str) -> str:
    """Build the user prompt containing both catalog texts."""
    return f"""Analyze these two product catalogs and find all matching/equivalent products between them.

=== CATALOG A ===
{text_a}

=== CATALOG B ===
{text_b}

Now find ALL product matches between these two catalogs. Return ONLY a JSON array as specified."""


# ─── Response Parsing ───

def parse_llm_response(response_text: str, min_confidence: float = 0.4) -> List[Match]:
    """Parse LLM JSON response into Match objects."""
    cleaned = response_text.strip()

    # Strip markdown code fences if present
    if cleaned.startswith("```"):
        first_newline = cleaned.index("\n")
        cleaned = cleaned[first_newline + 1:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        raw_matches = json.loads(cleaned)
    except json.JSONDecodeError as e:
        print(f"   WARNING: Failed to parse LLM response as JSON: {e}")
        print(f"   Response preview: {cleaned[:500]}...")
        # Attempt regex fallback: find first [...] block
        json_match = re.search(r'\[.*\]', cleaned, re.DOTALL)
        if json_match:
            try:
                raw_matches = json.loads(json_match.group())
            except json.JSONDecodeError:
                print(f"   ERROR: Could not extract valid JSON from LLM response.")
                return []
        else:
            print(f"   ERROR: No JSON array found in LLM response.")
            return []

    matches = []
    for i, item in enumerate(raw_matches):
        confidence = float(item.get("confidence", 0))
        if confidence < min_confidence:
            continue

        art_a = str(item.get("productA_article", "") or "")
        pzn_a = str(item.get("productA_pzn", "") or "")
        pn_a = str(item.get("productA_product_number", "") or "")
        art_b = str(item.get("productB_article", "") or "")
        pzn_b = str(item.get("productB_pzn", "") or "")
        pn_b = str(item.get("productB_product_number", "") or "")

        id_a = f"{art_a}_{i}" if art_a else f"ai_{i}_a"
        id_b = f"{pn_b}_{i}" if pn_b else f"ai_{i}_b"

        match = Match(
            productA_id=id_a,
            productB_id=id_b,
            productA_line=str(item.get("productA_line", "")),
            productB_line=str(item.get("productB_line", "")),
            confidence=confidence,
            explanation=str(item.get("explanation", "")),
            match_details={"source": "ai"},
            productA_article=art_a,
            productA_pzn=pzn_a,
            productA_product_number=pn_a,
            productB_article=art_b,
            productB_pzn=pzn_b,
            productB_product_number=pn_b,
        )
        matches.append(match)

    matches.sort(key=lambda m: m.confidence, reverse=True)
    return matches


# ─── Main Entry Point ───

def ai_match_products(
    catalog_a_path: str,
    catalog_b_path: str,
    provider_name: str = "anthropic",
    model: Optional[str] = None,
    min_confidence: float = 0.4,
) -> List[Match]:
    """
    Run AI-based product matching.

    Args:
        catalog_a_path: Path to first PDF catalog
        catalog_b_path: Path to second PDF catalog
        provider_name: "anthropic" or "openai"
        model: Optional model name override
        min_confidence: Minimum confidence threshold

    Returns:
        List of Match objects sorted by confidence descending
    """
    # 1. Initialize provider
    print(f"   Initializing {provider_name} provider...")
    if provider_name == "anthropic":
        provider = AnthropicProvider(model=model or "claude-sonnet-4-20250514")
    elif provider_name == "openai":
        provider = OpenAIProvider(model=model or "gpt-4o")
    else:
        print(f"Error: Unknown provider '{provider_name}'. Use 'anthropic' or 'openai'.")
        sys.exit(1)

    # 2. Extract PDF text
    print(f"   Extracting text from {catalog_a_path}...")
    text_a = extract_pdf_text(catalog_a_path)
    print(f"   Extracted {len(text_a):,} chars from Catalog A")

    print(f"   Extracting text from {catalog_b_path}...")
    text_b = extract_pdf_text(catalog_b_path)
    print(f"   Extracted {len(text_b):,} chars from Catalog B")

    # 3. Build prompt
    user_prompt = build_user_prompt(text_a, text_b)
    total_chars = len(SYSTEM_PROMPT) + len(user_prompt)
    print(f"   Total prompt size: {total_chars:,} chars (~{total_chars // 4:,} tokens)")

    # 4. Call LLM
    print(f"   Calling {provider_name} API (this may take 30-90 seconds)...")
    try:
        response_text = provider.complete(SYSTEM_PROMPT, user_prompt)
    except Exception as e:
        error_type = type(e).__name__
        print(f"\n   ERROR: API call failed ({error_type}): {e}")
        print(f"   Check your API key and network connection.")
        sys.exit(1)
    print(f"   Received {len(response_text):,} chars response")

    # 5. Parse response
    print(f"   Parsing matches...")
    matches = parse_llm_response(response_text, min_confidence=min_confidence)
    print(f"   Found {len(matches)} matches above {min_confidence} confidence")

    return matches
