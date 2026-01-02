# RAG Agent System Analysis
## Comprehensive Review for Accuracy Improvements

### Current Performance: 7.3/10 (73.3% accuracy)
- Work from Home: 100% ✓
- Vacation Policy: 66.7% (4/6)
- Expense Policy: 60% (3/5)

---

## 🔴 CRITICAL ISSUES

### 1. **Prompt Logic Error - Comparison Instructions**
**Location:** `policy_qa_assistant.py` lines 274-277

**Problem:**
```
CRITICAL: If the question asks "Is X within policy?"...
- COMPARE: If the amount in the question is GREATER THAN the limit, the answer is "NO"
- If the amount is LESS THAN OR EQUAL TO the limit, then "YES"
```

**Issue:** The prompt uses mathematical comparison language but the LLM is making logical errors. The evaluation shows:
- Question: "$320 a night" vs "$250 limit"
- LLM says: "Since $320 is within the $250 limit" (WRONG!)

**Root Cause:** The prompt doesn't emphasize that the LLM should **actually perform the math** or explicitly state the comparison.

**Fix Needed:** Add explicit examples or stronger instruction: "REMEMBER: $320 > $250, so it EXCEEDS the limit. Always state: 'NO, $320 exceeds the $250 limit.'"

---

### 2. **Reranking Inefficiency - Embedding Query Called Per Chunk**
**Location:** `policy_qa_assistant.py` lines 174-176

**Problem:**
```python
for chunk in chunks:
    chunk_content = chunk.page_content.lower()
    chunk_embedding = embeddings.embed_query(chunk.page_content)  # ❌ EXPENSIVE!
```

**Issue:** For 15-20 chunks, this calls the embedding API 15-20 times per question. This is:
- Slow (API latency × number of chunks)
- Expensive (each embedding call costs money)
- Inefficient (embeddings should be pre-computed)

**Root Cause:** Chunks are already embedded in the vector store, but we're re-embedding them during reranking.

**Fix Needed:** Use the pre-computed embeddings from the vector store or batch embed all chunks at once.

---

### 3. **Keyword Boosting May Hurt Accuracy**
**Location:** `policy_qa_assistant.py` lines 183-195

**Problem:**
```python
# Boost score if chunk contains numbers from the question
for num in question_numbers:
    if num in chunk_content:
        boost += 0.1  # ❌ This is a string match, not semantic
```

**Issue:**
- String matching "6" could match "6 months" when question asks about "6 years"
- Keyword boosting is too simplistic
- The boost values (0.1 per number, 0.05 per keyword) are arbitrary and may not help

**Example Failure:** 6-year PTO question might be matching wrong tier because "6" appears in multiple contexts.

**Fix Needed:** 
- Remove or reduce keyword boosting
- Use semantic similarity scores only
- Or implement more sophisticated keyword matching (exact phrases, not substrings)

---

### 4. **Filtering Logic May Lose Relevant Chunks**
**Location:** `policy_qa_assistant.py` lines 253-261

**Problem:**
```python
if policy_type_filter:
    filtered_chunks = [
        chunk for chunk in retrieved_chunks
        if chunk.metadata.get('policy_type') == policy_type_filter
    ]
    if filtered_chunks:
        retrieved_chunks = filtered_chunks  # ❌ May lose ALL chunks if filter returns empty
```

**Issue:** 
- If policy_type detection is wrong, ALL chunks get filtered out
- Falls back to empty list (actually, the code has a fallback, but the logic is confusing)
- For "gotcha" questions that span policies, filtering hurts accuracy

**Example Failure:** "Does company pay for internet if on jury duty?" - filters to vacation policy, misses work-from-home context.

**Fix Needed:** Use hybrid retrieval (filtered + non-filtered) or softer filtering (boost, don't exclude).

---

### 5. **Missing Number Extraction for Tier Matching**
**Location:** `policy_qa_assistant.py` lines 167-169

**Problem:**
```python
question_numbers = re.findall(r'\d+', question)
key_terms = ["year", "years", "week", "weeks", "month", "months", "pto", "accrue", "accrual"]
```

**Issue:** 
- Extracts "6" from "6 years" but doesn't preserve context
- For PTO accrual questions, needs to match "6 years" → Tier 3 (72+ months)
- The reranking doesn't prioritize chunks with matching tenure tiers

**Example Failure:** "6 years" question gets Tier 2 chunks (6.15 hours) instead of Tier 3 (7.69 hours).

**Fix Needed:** Extract numbers WITH context ("6 years" = 72 months) and boost chunks containing matching tier ranges.

---

### 6. **Prompt Doesn't Handle Negative Conditions**
**Location:** `policy_qa_assistant.py` line 279

**Problem:**
```python
"If the policy has conditions like 'only if', 'unless', or 'requires', your answer MUST reflect those conditions."
```

**Issue:** 
- The TSA PreCheck question has negative logic: "reimbursable unless role requires >50% travel"
- This means: if role DOES require >50% travel → NOT reimbursable
- If role does NOT require >50% travel → reimbursable
- LLM is getting confused by double negatives

**Example Failure:** TSA PreCheck answer says "YES" when it should say "Only if..."

**Fix Needed:** Add explicit instruction for negative conditions: "If policy says 'unless X', then it's allowed UNLESS X is true."

---

## 🟡 MODERATE ISSUES

### 7. **Chunk Size May Split Important Context**
**Location:** `policy_qa_assistant.py` lines 82-84

**Problem:** 
- Chunk size: 800 chars
- Tier/limit information might be split across chunks
- Example: "$250 cap" in one chunk, "Tier 2 cities" in another

**Impact:** Moderate - reranking helps but may still miss connections

**Fix Needed:** Consider larger chunks (1000-1200) or ensure key phrases stay together.

---

### 8. **No Explicit Answer Format Instruction**
**Location:** `policy_qa_assistant.py` lines 288-290

**Problem:**
```python
"Provide a clear answer based ONLY on the context above."
```

**Issue:** LLM is verbose and includes unnecessary context in answers. For threshold questions, should just say "NO, exceeds limit" but instead gives long explanation.

**Fix Needed:** Add: "For yes/no questions, start with YES or NO. For amount questions, give the number first."

---

### 9. **Retriever Created Per Question**
**Location:** `policy_qa_assistant.py` line 250

**Problem:**
```python
base_retriever = vectorstore.as_retriever(search_kwargs={"k": initial_k})
```

**Issue:** Creating retriever inside the function (minor inefficiency, but retriever should be reusable)

**Fix Needed:** Create retriever once outside the function or cache it.

---

## 🟢 MINOR OPTIMIZATIONS

### 10. **Hardcoded Model Name**
**Location:** `policy_qa_assistant.py` line 298

**Problem:** `model="gpt-3.5-turbo"` is hardcoded. Could use `gpt-4` for better reasoning.

**Impact:** Minor - accuracy improvement potential but more expensive.

---

### 11. **No Temperature Tuning**
**Location:** `policy_qa_assistant.py` line 298

**Problem:** `temperature=0` is good for facts, but might be too deterministic for complex reasoning.

**Impact:** Minor - current setting is reasonable.

---

## 📊 PRIORITY FIXES (Order by Impact)

### HIGH PRIORITY (Will significantly improve accuracy):
1. **Fix prompt comparison logic** - Add explicit examples or stronger math instructions
2. **Fix reranking embedding inefficiency** - Use pre-computed embeddings
3. **Improve number/tier matching** - Extract context-aware numbers for PTO questions
4. **Fix negative condition handling** - Add explicit "unless" logic instructions

### MEDIUM PRIORITY (Will help specific test cases):
5. **Remove/reduce keyword boosting** - It may be hurting more than helping
6. **Improve filtering logic** - Don't filter too aggressively
7. **Add explicit answer format** - Make answers more concise and direct

### LOW PRIORITY (Optimizations):
8. **Optimize chunk size** - Test if larger chunks help
9. **Reusable retriever** - Minor performance improvement
10. **Model selection** - Consider GPT-4 for complex reasoning

---

## 🎯 RECOMMENDED ACTION PLAN

### Phase 1: Fix Critical Logic Errors
1. Rewrite prompt with explicit comparison examples
2. Fix reranking to use pre-computed embeddings
3. Add number extraction with context (for tier matching)

### Phase 2: Improve Prompt Engineering
4. Add explicit negative condition handling
5. Add answer format instructions
6. Test different prompt phrasings

### Phase 3: Optimize Retrieval
7. Remove or refine keyword boosting
8. Implement hybrid filtering (soft filter, not hard exclude)
9. Test different chunk sizes

### Expected Outcome:
- Fix 2-3 failing tests (threshold, TSA PreCheck, 6-year PTO)
- Accuracy: 7.3/10 → 8.5-9.0/10
- Expense Policy: 60% → 80-100%
- Vacation Policy: 66.7% → 83-100%

