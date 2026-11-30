# TravelMind Grounding and Fallback Robustness Report

### 1. Fallback Generation Verification
- **Test**: No-API-Key Fallback Plan Generation
- **Status**: **PASSED**
- **Tested Destination**: Goa
- **Schema Conformance**: Passed
- **Itinerary Generation**: 3 days generated without API keys.
- **Fallback Mechanism**: Pure structured template synthesis from local destination metadata chunks (`_fallback_json`).

### 2. Grounding Claims Dataset
- **Total Destinations**: 5 (Goa, Hampi, Manali, Varanasi, Jaipur)
- **Total Extracted Claims**: 100
- **Conditions Compared**: `with_rag` (context-grounded) vs `without_rag` (zero-context generation)
- **Claims File**: [`grounding_claims.csv`](file:///C:/Users/7105s/Travel-Agent/backend/ml_eval/results/grounding_claims.csv)

| Destination | Condition | Total Extracted Claims | Sample Claim Category |
| :--- | :---: | :---: | :--- |
| Goa | with_rag | 10 | Attractions, Food, Transport |
| Goa | without_rag | 10 | Overview, Attractions, Food |
| Hampi | with_rag | 10 | Attractions, Food, Transport |
| Hampi | without_rag | 10 | Overview, Attractions, Food |
| Manali | with_rag | 10 | Attractions, Food, Transport |
| Manali | without_rag | 10 | Overview, Attractions, Food |
| Varanasi | with_rag | 10 | Attractions, Food, Transport |
| Varanasi | without_rag | 10 | Overview, Attractions, Food |
| Jaipur | with_rag | 10 | Attractions, Food, Transport |
| Jaipur | without_rag | 10 | Overview, Attractions, Food |

> [!NOTE]
> Evaluators should open `grounding_claims.csv` and mark `kb_supported` as `1` (claim is accurately supported by verified travel facts) or `0` (hallucination, incorrect timing, or inaccurate location details).
