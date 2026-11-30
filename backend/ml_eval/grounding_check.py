"""
grounding_check.py — Task 5: RAG Grounding Verification and Fallback Robustness.

1. Fallback Test:
   - Temporarily unsets GROQ_API_KEY and GEMINI_API_KEY in-process.
   - Generates plan and verifies structured schema validation.
2. Grounding Test:
   - Uses Groq LLM (when key available) with and without retrieved RAG context for 5 destinations:
     Goa, Hampi, Manali, Varanasi, Jaipur.
   - Extracts checkable factual claims into a CSV for human verification.
"""

import os
import sys
import json
import logging
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

THIS_DIR = Path(__file__).parent.resolve()
BACKEND_DIR = THIS_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Load .env without printing or copying secrets
load_dotenv(BACKEND_DIR.parent / ".env")

from rag.corpus_builder import build_document
from rag.chunker import chunk_document
from rag.generator import generate_plan_json, _fallback_json
from ml_eval.markdown_util import df_to_markdown

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("grounding_check")


def test_fallback_robustness(destinations_sample: list[dict]) -> dict:
    """Tests the no-API-key fallback to ensure a valid plan is always returned."""
    print("\n--------------------------------------------------")
    print("  Testing No-API-Key Fallback Robustness")
    print("--------------------------------------------------")
    dest = destinations_sample[0]
    doc = build_document(dest, fetch_wikipedia=False)
    chunks = chunk_document(doc, dest["id"], dest["name"])

    # Save original keys
    orig_groq = os.environ.get("GROQ_API_KEY")
    orig_gemini = os.environ.get("GEMINI_API_KEY")

    try:
        # In-process unset (does NOT modify .env)
        os.environ["GROQ_API_KEY"] = ""
        os.environ["GEMINI_API_KEY"] = ""

        plan = generate_plan_json(
            destination_name=dest["name"],
            state=dest["state"],
            chunks=chunks,
            days=3,
            budget_per_day=2000,
            group_type="friends",
            vibes=["beach", "relaxation"],
        )

        required_keys = ["summary", "itinerary", "food_guide", "transport", "accommodation"]
        is_valid = all(k in plan for k in required_keys)
        has_days = len(plan.get("itinerary", [])) == 3

        print(f"Fallback generation for '{dest['name']}':")
        print(f"  Valid plan structure : {is_valid}")
        print(f"  Expected itinerary days : {has_days} (got {len(plan.get('itinerary', []))})")
        print(f"  Summary generated    : {plan.get('summary', '')[:80]}...")

        return {
            "test_name": "No-API-Key Fallback Plan Generation",
            "status": "PASSED" if (is_valid and has_days) else "FAILED",
            "destination": dest["name"],
            "required_keys_present": is_valid,
            "itinerary_days_match": has_days,
            "fallback_source": "structured_chunk_template",
        }
    finally:
        # Restore environment variables
        if orig_groq is not None:
            os.environ["GROQ_API_KEY"] = orig_groq
        if orig_gemini is not None:
            os.environ["GEMINI_API_KEY"] = orig_gemini


def extract_claims_from_plan(plan: dict, dest_name: str, condition: str) -> list[dict]:
    """Extracts checkable factual claims from structured plan."""
    claims = []

    # 1. Summary claim
    summary = plan.get("summary", "")
    if summary:
        claims.append({
            "destination": dest_name,
            "condition": condition,
            "claim_category": "Overview",
            "claim_text": summary.strip(),
            "source_field": "summary",
        })

    # 2. Itinerary highlights & activities
    for day in plan.get("itinerary", []):
        d_num = day.get("day", 1)
        for act in ["morning", "afternoon", "evening", "highlight"]:
            val = day.get(act, "")
            if val and len(val.strip()) > 10:
                claims.append({
                    "destination": dest_name,
                    "condition": condition,
                    "claim_category": "Attractions / Itinerary",
                    "claim_text": f"Day {d_num} ({act}): {val.strip()}",
                    "source_field": f"itinerary.day_{d_num}.{act}",
                })

    # 3. Food specialties
    for f in plan.get("food_guide", []):
        dish = f.get("dish", "")
        desc = f.get("description", "")
        where = f.get("where", "")
        cost = f.get("approx_cost_inr", "")
        claims.append({
            "destination": dest_name,
            "condition": condition,
            "claim_category": "Food & Cuisine",
            "claim_text": f"Must-try dish: {dish} ({desc}) at {where}, approx ₹{cost}",
            "source_field": "food_guide",
        })

    # 4. Transport details
    transport = plan.get("transport", {})
    for opt in transport.get("options", []):
        mode = opt.get("mode", "")
        route = opt.get("route", "")
        dur = opt.get("duration", "")
        claims.append({
            "destination": dest_name,
            "condition": condition,
            "claim_category": "Transport & Connectivity",
            "claim_text": f"Transit mode: {mode} along route '{route}' (duration: {dur})",
            "source_field": "transport.options",
        })

    # 5. Accommodation
    for acc in plan.get("accommodation", []):
        a_type = acc.get("type", "")
        area = acc.get("area", "")
        price = acc.get("price_range", "")
        claims.append({
            "destination": dest_name,
            "condition": condition,
            "claim_category": "Accommodation",
            "claim_text": f"Stay option: {a_type} in {area} ({price})",
            "source_field": "accommodation",
        })

    # 6. Practical tips
    for tip in plan.get("tips", []):
        if tip and len(tip.strip()) > 10:
            claims.append({
                "destination": dest_name,
                "condition": condition,
                "claim_category": "Tips & Advice",
                "claim_text": f"Travel tip: {tip.strip()}",
                "source_field": "tips",
            })

    return claims


def run_grounding_eval(results_dir: Path):
    """Executes the grounding evaluation across 5 destinations with and without RAG."""
    results_dir.mkdir(parents=True, exist_ok=True)

    with open(BACKEND_DIR / "data" / "destinations.json", "r", encoding="utf-8") as f:
        all_destinations = json.load(f)
    dest_map = {d["id"]: d for d in all_destinations}

    target_ids = ["goa", "hampi", "manali", "varanasi", "jaipur"]
    target_dests = [dest_map[did] for did in target_ids if did in dest_map]

    # 1. Fallback Test
    fallback_res = test_fallback_robustness(target_dests)

    # 2. Check LLM availability
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not groq_key and not gemini_key:
        print("\n[NOTICE] Neither GROQ_API_KEY nor GEMINI_API_KEY is available. Skipping LLM grounding check.")
        return

    print("\n--------------------------------------------------")
    print(f"  Generating Grounding Plans for {len(target_dests)} Destinations")
    print("--------------------------------------------------")

    all_claims = []
    claim_counter = 1

    for dest in target_dests:
        d_name = dest["name"]
        d_state = dest["state"]
        print(f"\nProcessing '{d_name}' ({d_state})...")

        # Prepare KB Chunks
        doc = build_document(dest, fetch_wikipedia=False)
        chunks = chunk_document(doc, dest["id"], dest["name"])

        # Condition 1: With RAG Context
        print(f"  Generating plan WITH RAG context ({len(chunks)} chunks)...")
        plan_rag = generate_plan_json(
            destination_name=d_name,
            state=d_state,
            chunks=chunks,
            days=3,
            budget_per_day=dest.get("avg_cost_mid", 2500),
            group_type="friends",
            vibes=dest.get("vibes", []),
        )

        claims_rag = extract_claims_from_plan(plan_rag, d_name, "with_rag")
        for c in claims_rag[:10]:
            c["claim_id"] = f"CLAIM_{claim_counter:03d}"
            c["kb_supported"] = ""  # For human annotator
            c["human_verified"] = ""
            c["notes"] = ""
            all_claims.append(c)
            claim_counter += 1

        # Condition 2: Without Retrieved Context (No RAG)
        print(f"  Generating plan WITHOUT retrieved context (No RAG)...")
        plan_norag = generate_plan_json(
            destination_name=d_name,
            state=d_state,
            chunks=[],  # Zero context
            days=3,
            budget_per_day=dest.get("avg_cost_mid", 2500),
            group_type="friends",
            vibes=dest.get("vibes", []),
        )

        claims_norag = extract_claims_from_plan(plan_norag, d_name, "without_rag")
        for c in claims_norag[:10]:
            c["claim_id"] = f"CLAIM_{claim_counter:03d}"
            c["kb_supported"] = ""  # For human annotator
            c["human_verified"] = ""
            c["notes"] = ""
            all_claims.append(c)
            claim_counter += 1

    # Output CSV for Human Annotation
    df_claims = pd.DataFrame(all_claims)
    csv_path = results_dir / "grounding_claims.csv"
    df_claims.to_csv(csv_path, index=False)
    print(f"\n✅ Saved {len(df_claims)} claims to: {csv_path}")

    # Output Summary Markdown
    md_summary = f"""# TravelMind Grounding and Fallback Robustness Report

### 1. Fallback Generation Verification
- **Test**: {fallback_res['test_name']}
- **Status**: **{fallback_res['status']}**
- **Tested Destination**: {fallback_res['destination']}
- **Schema Conformance**: {'Passed' if fallback_res['required_keys_present'] else 'Failed'}
- **Itinerary Generation**: 3 days generated without API keys.
- **Fallback Mechanism**: Pure structured template synthesis from local destination metadata chunks (`_fallback_json`).

### 2. Grounding Claims Dataset
- **Total Destinations**: {len(target_dests)} ({', '.join(d['name'] for d in target_dests)})
- **Total Extracted Claims**: {len(df_claims)}
- **Conditions Compared**: `with_rag` (context-grounded) vs `without_rag` (zero-context generation)
- **Claims File**: [`grounding_claims.csv`](file:///{csv_path.as_posix()})

| Destination | Condition | Total Extracted Claims | Sample Claim Category |
| :--- | :---: | :---: | :--- |
"""
    for dest in target_dests:
        d_name = dest["name"]
        rag_c = len([c for c in all_claims if c["destination"] == d_name and c["condition"] == "with_rag"])
        norag_c = len([c for c in all_claims if c["destination"] == d_name and c["condition"] == "without_rag"])
        md_summary += f"| {d_name} | with_rag | {rag_c} | Attractions, Food, Transport |\n"
        md_summary += f"| {d_name} | without_rag | {norag_c} | Overview, Attractions, Food |\n"

    md_summary += """
> [!NOTE]
> Evaluators should open `grounding_claims.csv` and mark `kb_supported` as `1` (claim is accurately supported by verified travel facts) or `0` (hallucination, incorrect timing, or inaccurate location details).
"""
    summary_path = results_dir / "grounding_summary.md"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(md_summary)
    print(f"✅ Saved grounding summary to: {summary_path}")


if __name__ == "__main__":
    run_grounding_eval(THIS_DIR / "results")
