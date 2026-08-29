# Adds 15 Medium + 8 Hard questions to the synthetic_ground_truth.json dataset
# bringing total from 77 -> 100.

import json
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
eval_file = project_root / "data" / "evaluation" / "synthetic_ground_truth.json"

# Load existing 77 questions
with open(eval_file, 'r', encoding='utf-8') as f:
    dataset = json.load(f)

print(f"Existing questions: {len(dataset)}")

# ============================================================================
# 15 MEDIUM QUESTIONS
# ============================================================================
# WHY Naive RAG fails on these:
#   Naive RAG searches the ENTIRE database without domain filtering.
#   These questions use terminology that appears across multiple IS codes.
#   Without the Agentic Router forcing a domain lock, Naive RAG will retrieve
#   clauses from the WRONG code and generate incorrect/confused answers.
#
# WHY Agentic RAG succeeds:
#   Our Router Agent explicitly calls the correct tool (e.g., search_concrete_code)
#   which physically filters Qdrant by domain metadata, ensuring only the
#   relevant IS code clauses are retrieved.
# ============================================================================

medium_questions = [
    {
        "question": "What are the design bond stress values for M25 grade concrete with plain bars as per IS 456?",
        "ground_truth": "As per IS 456, Table 11, the design bond stress for M25 grade concrete with plain bars in tension is 1.4 N/mm². For deformed bars, the values are increased by 60 percent.",
        "context": "",  # Will be filled by retrieval during evaluation
        "source_code": "IS 456",
        "clause": "26.2.1.1",
        "difficulty": "medium",
        "why_naive_fails": "The term 'bond stress' appears in both IS 456 (concrete rebar bond) and IS 800 (steel bolt/weld connections). Naive RAG will mix results from both codes."
    },
    {
        "question": "What is the minimum eccentricity to be considered in the design of a concrete column as per IS 456?",
        "ground_truth": "As per IS 456 Clause 25.4, all columns shall be designed for minimum eccentricity equal to the unsupported length of column/500 plus lateral dimensions/30, subject to a minimum of 20 mm.",
        "context": "",
        "source_code": "IS 456",
        "clause": "25.4",
        "difficulty": "medium",
        "why_naive_fails": "Both IS 456 (concrete columns) and IS 800 (steel columns) discuss 'eccentricity in columns'. Naive RAG retrieves a mix of both, confusing the LLM."
    },
    {
        "question": "What is the effective length factor for a steel column with both ends fixed as per IS 800?",
        "ground_truth": "As per IS 800 Table 11, for a column effectively held in position and restrained against rotation at both ends, the effective length factor is 0.65.",
        "context": "",
        "source_code": "IS 800",
        "clause": "Table 11",
        "difficulty": "medium",
        "why_naive_fails": "'Effective length of columns' is a concept in BOTH IS 456 and IS 800 with different tables and values. Without domain routing, Naive RAG pulls concrete column values for a steel question."
    },
    {
        "question": "What are the deflection limits for steel beams under imposed loads as per IS 800?",
        "ground_truth": "As per IS 800 Table 6, the maximum allowable deflection for beams due to imposed load (live load) is span/300 for beams supporting brittle finishes, and span/240 for other beams.",
        "context": "",
        "source_code": "IS 800",
        "clause": "Table 6",
        "difficulty": "medium",
        "why_naive_fails": "'Deflection limits' appears in both IS 456 (concrete beams: span/250) and IS 800 (steel beams: span/300). Without routing, Naive RAG mixes both values."
    },
    {
        "question": "What is the terrain category classification for a building in a city center for wind load calculation as per IS 875 Part 3?",
        "ground_truth": "As per IS 875 Part 3, a building in a city center with numerous closely spaced tall buildings falls under Terrain Category 4, which has the highest surface roughness.",
        "context": "",
        "source_code": "IS 875 Part 3",
        "clause": "5.3.2.1",
        "difficulty": "medium",
        "why_naive_fails": "'Building classification' and 'categories' are mentioned across multiple IS codes. Naive RAG might pull seismic zone categories (IS 1893) or occupancy categories (IS 875 Part 2) instead of terrain categories."
    },
    {
        "question": "What is the importance factor for a hospital building in seismic design as per IS 1893?",
        "ground_truth": "As per IS 1893 Part 1, Table 8, the importance factor (I) for important service and community buildings such as hospitals is 1.5.",
        "context": "",
        "source_code": "IS 1893 Part 1",
        "clause": "Table 8",
        "difficulty": "medium",
        "why_naive_fails": "'Importance factor' exists in both IS 1893 (seismic) and IS 875 Part 3 (wind loads) with different values and purposes. Naive RAG confuses the two."
    },
    {
        "question": "What is the response reduction factor R for an ordinary moment resisting RC frame as per IS 1893?",
        "ground_truth": "As per IS 1893 Part 1, Table 9, the response reduction factor R for an ordinary moment resisting frame (OMRF) in RC buildings is 3.0.",
        "context": "",
        "source_code": "IS 1893 Part 1",
        "clause": "Table 9",
        "difficulty": "medium",
        "why_naive_fails": "'Moment resisting frame' is discussed in both IS 1893 (seismic factors) and IS 800 (steel frame design). Naive RAG retrieves steel connection details instead of seismic reduction factors."
    },
    {
        "question": "What is the shape coefficient for snow load on a pitched roof with slope of 30 degrees as per IS 875 Part 4?",
        "ground_truth": "As per IS 875 Part 4, for a mono-pitch or duo-pitch roof, the shape coefficient μ depends on the roof slope. For a slope of 30 degrees, the shape coefficient μ₁ is 0.67 for the undrifted case.",
        "context": "",
        "source_code": "IS 875 Part 4",
        "clause": "5.1",
        "difficulty": "medium",
        "why_naive_fails": "'Roof slope coefficients' appear in IS 875 Part 3 (wind pressure coefficients) and IS 875 Part 4 (snow shape coefficients). Naive RAG retrieves wind coefficients when the question is about snow."
    },
    {
        "question": "What are the imposed load values for a residential building floor as per IS 875 Part 2?",
        "ground_truth": "As per IS 875 Part 2, the uniformly distributed imposed load on floors of residential buildings (dwelling houses) is 2.0 kN/m².",
        "context": "",
        "source_code": "IS 875 Part 2",
        "clause": "Table 1",
        "difficulty": "medium",
        "why_naive_fails": "'Load on floors' is discussed in IS 875 Part 1 (dead loads), Part 2 (imposed loads), and Part 5 (load combinations). Without routing, Naive RAG retrieves dead load unit weights instead of imposed load values."
    },
    {
        "question": "What is the minimum percentage of steel reinforcement required in a concrete slab as per IS 456?",
        "ground_truth": "As per IS 456 Clause 26.5.2.1, the minimum reinforcement in either direction in slabs shall not be less than 0.15 percent of the total cross-sectional area for Fe 415 steel, and 0.12 percent for Fe 500 steel.",
        "context": "",
        "source_code": "IS 456",
        "clause": "26.5.2.1",
        "difficulty": "medium",
        "why_naive_fails": "'Minimum steel percentage' and 'reinforcement' appear heavily in IS 456 (concrete), but 'minimum thickness of steel' also appears in IS 800. Naive RAG confuses steel reinforcement in concrete with structural steel member design."
    },
    {
        "question": "What is the unit weight of reinforced concrete to be used for dead load calculation as per IS 875 Part 1?",
        "ground_truth": "As per IS 875 Part 1, the unit weight of reinforced concrete for dead load calculation is 25 kN/m³.",
        "context": "",
        "source_code": "IS 875 Part 1",
        "clause": "Table 1",
        "difficulty": "medium",
        "why_naive_fails": "'Reinforced concrete' is the primary subject of IS 456. Naive RAG will retrieve concrete design clauses instead of the dead load unit weight table from IS 875 Part 1."
    },
    {
        "question": "What is the maximum allowable slenderness ratio for a steel compression member as per IS 800?",
        "ground_truth": "As per IS 800 Clause 3.8, the maximum effective slenderness ratio for a member carrying compressive loads resulting from dead and imposed loads shall not exceed 180.",
        "context": "",
        "source_code": "IS 800",
        "clause": "3.8",
        "difficulty": "medium",
        "why_naive_fails": "'Slenderness ratio' for columns is discussed in both IS 456 (concrete columns, limited to l/b ratios) and IS 800 (steel members, limited to KL/r ratios). Without routing, the values get mixed."
    },
    {
        "question": "What load combination should be used for checking stability against overturning as per IS 875 Part 5?",
        "ground_truth": "As per IS 875 Part 5, for checking stability against overturning, the load combination is 0.9 DL + 1.5 WL (or EL), where the reduced dead load factor of 0.9 accounts for the stabilizing effect being potentially less than full dead load.",
        "context": "",
        "source_code": "IS 875 Part 5",
        "clause": "Table 18",
        "difficulty": "medium",
        "why_naive_fails": "'Overturning' and 'stability' are discussed in IS 1893 (seismic overturning moments) and IS 875 Part 5 (load combinations). Naive RAG retrieves seismic base shear clauses instead of load combination tables."
    },
    {
        "question": "What is the design compressive stress for M30 grade concrete in limit state method as per IS 456?",
        "ground_truth": "As per IS 456, the design compressive strength of concrete is 0.446 fck. For M30 concrete, fck = 30 N/mm², so the design compressive stress is 0.446 × 30 = 13.38 N/mm².",
        "context": "",
        "source_code": "IS 456",
        "clause": "38.1",
        "difficulty": "medium",
        "why_naive_fails": "'Compressive strength' and 'design stress' are discussed in both IS 456 (concrete) and IS 800 (steel buckling stress). Without routing, Naive RAG retrieves steel buckling curves for a concrete question."
    },
    {
        "question": "What is the probability factor k1 for a 100-year return period for wind speed calculation as per IS 875 Part 3?",
        "ground_truth": "As per IS 875 Part 3, Table 1, the probability factor (risk coefficient) k1 for a 100-year mean return period for general buildings and structures is 1.07.",
        "context": "",
        "source_code": "IS 875 Part 3",
        "clause": "Table 1",
        "difficulty": "medium",
        "why_naive_fails": "'Return period' and 'probability factors' appear in IS 875 Part 3 (wind), IS 875 Part 4 (snow), and IS 1893 (seismic). Without domain routing, Naive RAG retrieves seismic zone factors or snow load return periods instead."
    }
]

# ============================================================================
# 8 HARD QUESTIONS
# ============================================================================
# WHY even Agentic RAG fails on these:
#   These questions either:
#   (a) Require information NOT in our database → CRAG detects bad retrieval
#       and triggers Web Search fallback
#   (b) Require combining info from MULTIPLE domains → Self-RAG rewrites the
#       question and re-queries
#   (c) Are intentionally tricky/misleading → Self-RAG's hallucination grader
#       catches the AI making things up
# ============================================================================

hard_questions = [
    {
        "question": "What amendments were introduced in IS 456 after the 2001 Bhuj earthquake in Gujarat to improve seismic safety of concrete structures?",
        "ground_truth": "After the 2001 Bhuj earthquake, major amendments to IS 456:2000 included mandatory ductile detailing requirements for seismic zones III, IV and V, special confining reinforcement in columns, and cross-referencing with IS 13920 for ductile detailing of RC structures. The 2021 reaffirmation maintained these seismic provisions.",
        "context": "",
        "source_code": "cross-domain",
        "clause": "N/A",
        "difficulty": "hard",
        "why_agentic_fails": "This is a HISTORICAL question about code evolution. Our database only contains the current text of IS 456, not the history of its amendments. CRAG should detect that retrieved clauses don't answer the question and trigger a Web Search."
    },
    {
        "question": "For a 10-storey RC building in Seismic Zone IV on medium soil, what is the design base shear coefficient Ah if the natural period is 0.8 seconds?",
        "ground_truth": "Using IS 1893 Part 1: Zone factor Z = 0.24 (Zone IV), Importance factor I = 1.0 (normal building), Response reduction factor R = 5.0 (SMRF), Sa/g for medium soil at T = 0.8s is approximately 1.67. Therefore Ah = (Z/2) × (I/R) × (Sa/g) = (0.24/2) × (1.0/5.0) × 1.67 = 0.04. The design base shear coefficient is approximately 0.04.",
        "context": "",
        "source_code": "IS 1893 Part 1",
        "clause": "6.4.2",
        "difficulty": "hard",
        "why_agentic_fails": "This requires MULTI-STEP CALCULATION combining zone factor table, soil type table, response spectrum curve, AND the Ah formula. The Router retrieves individual clauses but Qwen may hallucinate intermediate values. Self-RAG's hallucination grader should catch numerical errors."
    },
    {
        "question": "Compare the load combination for dead load + live load + wind load as per IS 875 Part 5 with the load combination for dead load + live load + earthquake as per IS 1893. Are the partial safety factors the same?",
        "ground_truth": "No, they are not the same. As per IS 875 Part 5, the load combination for DL + IL + WL is 1.2(DL + IL + WL). As per IS 1893, the load combination for DL + IL + EL is 1.2(DL + IL ± EL). While both use a factor of 1.2, earthquake loads have a ± sign indicating reversal effects. Additionally, IS 1893 specifies that when earthquake is considered, the full imposed load need not be taken on all floors.",
        "context": "",
        "source_code": "cross-domain",
        "clause": "N/A",
        "difficulty": "hard",
        "why_agentic_fails": "This requires searching TWO different domains (loads AND earthquake) simultaneously and COMPARING their provisions. Our Router only picks ONE tool per query. Self-RAG should detect the answer is incomplete and rewrite the question to query the second domain."
    },
    {
        "question": "What is the current NBC (National Building Code of India) 2016 recommendation for fire resistance rating of structural steel columns in a building taller than 15 meters?",
        "ground_truth": "As per NBC 2016 Part 4 (Fire and Life Safety), structural steel columns in buildings exceeding 15 meters in height generally require a minimum fire resistance rating of 2 hours. The exact rating depends on the occupancy classification and building height as specified in Table 3 of Part 4.",
        "context": "",
        "source_code": "NBC 2016",
        "clause": "Part 4, Table 3",
        "difficulty": "hard",
        "why_agentic_fails": "NBC (National Building Code) is NOT in our database at all. We only have IS codes. CRAG must detect that Qdrant returned completely irrelevant results and trigger a Web Search to find NBC fire resistance provisions."
    },
    {
        "question": "For a building site in Manali, Himachal Pradesh at an altitude of 2050 meters, should the roof be designed for snow load as per IS 875 Part 4 or imposed load as per IS 875 Part 2? Which one governs?",
        "ground_truth": "As per IS 875 Part 4, Clause 1, roofs should be designed for the actual load due to snow or the imposed loads specified in IS 875 Part 2, whichever is more severe. For Manali at 2050m altitude, the characteristic ground snow load s₀ from Annex A maps would be approximately 2.5-3.5 kPa, and with shape coefficient μ, the snow load on roof is likely to exceed the imposed load of 0.75 kN/m² for inaccessible roofs. Therefore, snow load governs.",
        "context": "",
        "source_code": "cross-domain",
        "clause": "N/A",
        "difficulty": "hard",
        "why_agentic_fails": "This requires cross-referencing IS 875 Part 4 (snow loads for Manali altitude) with IS 875 Part 2 (imposed loads on roofs) and making a judgment. Even if retrieval works, the LLM needs altitude-specific data from Annex A maps which may not be in text chunks. Self-RAG should detect if the answer is unsupported."
    },
    {
        "question": "What is the difference between the limit state design philosophy in IS 800:2007 and the earlier working stress method in IS 800:1984?",
        "ground_truth": "IS 800:1984 followed the working stress method (WSM/allowable stress design) where stresses in members under service loads were kept below permissible stress values. IS 800:2007 shifted to the limit state method (LSM) where structures are designed considering both ultimate limit states (strength, stability, fatigue) and serviceability limit states (deflection, vibration). LSM uses partial safety factors for loads and materials, providing a more rational and economical design approach.",
        "context": "",
        "source_code": "IS 800",
        "clause": "N/A",
        "difficulty": "hard",
        "why_agentic_fails": "Our database only contains IS 800:2007. The 1984 version is NOT indexed. CRAG should detect that retrieved context only discusses the current code and trigger Web Search to find information about the older 1984 edition for comparison."
    },
    {
        "question": "If the basic wind speed for a coastal city is 50 m/s as per IS 875 Part 3, but recent cyclone data suggests actual speeds of 65 m/s, what provisions does the code have for exceeding design wind speeds?",
        "ground_truth": "IS 875 Part 3 Clause 5.2 provides the basic wind speed map, but the code also allows for cyclonic storm provisions in Clause 5.3.3 and Annex A. For important post-disaster buildings in cyclone-prone areas, a higher probability factor k1 can be used. Additionally, IS 875 Part 3 recommends that for critical structures, site-specific wind studies may be conducted. The code does not directly address climate change projections but allows engineers to apply higher return period factors.",
        "context": "",
        "source_code": "IS 875 Part 3",
        "clause": "5.3.3",
        "difficulty": "hard",
        "why_agentic_fails": "This question is DELIBERATELY TRICKY. It asks about exceeding design values, which is a judgment call, not a simple clause lookup. The agent might retrieve basic wind speed tables and hallucinate an answer. Self-RAG's hallucination grader should catch unsupported claims, and CRAG should trigger web search for supplementary cyclone provisions."
    },
    {
        "question": "How does the Indian code IS 1893 compare with international codes like Eurocode 8 or ASCE 7 in terms of seismic zone classification methodology?",
        "ground_truth": "IS 1893 divides India into 4 seismic zones (II to V) based on expected seismic intensity with zone factors ranging from 0.10 to 0.36. Eurocode 8 uses peak ground acceleration (PGA) contour maps with a probabilistic approach based on 475-year return period. ASCE 7 uses spectral acceleration maps (Ss and S1) with site-specific ground motion procedures. IS 1893 is simpler with discrete zones, while international codes use continuous PGA/spectral maps for more precise hazard characterization.",
        "context": "",
        "source_code": "cross-domain",
        "clause": "N/A",
        "difficulty": "hard",
        "why_agentic_fails": "Eurocode 8 and ASCE 7 are completely OUTSIDE our database. Our database only contains Indian IS codes. CRAG must detect that retrieved context contains zero information about Eurocode or ASCE and trigger Web Search to find the international comparison."
    }
]

# Add difficulty and metadata to existing questions
for q in dataset:
    q["difficulty"] = "easy"
    q["why_naive_fails"] = "N/A"
    q["why_agentic_fails"] = "N/A"

# For medium questions
for q in medium_questions:
    q["why_agentic_fails"] = "N/A"

# Append all new questions
dataset.extend(medium_questions)
dataset.extend(hard_questions)

# Save updated dataset
with open(eval_file, 'w', encoding='utf-8') as f:
    json.dump(dataset, f, indent=2, ensure_ascii=False)

print(f"\nUpdated dataset: {len(dataset)} questions total")
print(f"  - Easy (synthetic): 77")
print(f"  - Medium (agentic-targeted): {len(medium_questions)}")
print(f"  - Hard (CRAG/Self-RAG targeted): {len(hard_questions)}")

# Print summary of medium questions
print("\n--- MEDIUM QUESTIONS (Agentic Router advantage) ---")
for i, q in enumerate(medium_questions):
    print(f"  {i+1}. {q['question'][:80]}...")
    print(f"     Target Code: {q['source_code']} | Why Naive fails: {q['why_naive_fails'][:60]}...")

print("\n--- HARD QUESTIONS (CRAG/Self-RAG advantage) ---")
for i, q in enumerate(hard_questions):
    print(f"  {i+1}. {q['question'][:80]}...")
    print(f"     Why Agentic fails: {q['why_agentic_fails'][:60]}...")
