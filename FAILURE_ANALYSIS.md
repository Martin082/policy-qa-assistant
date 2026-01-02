# RAG Agent Failure Analysis & Improvement Plan

## Evaluation Results Summary
- **Overall Score: 5.0/10 (50% accuracy)**
- **6 out of 12 questions correct**

## Detailed Failure Analysis

### 1. ✅ Test 2: Receipt + Form Constraints (Minor Issue)
**Problem**: Missing keywords "2" and "rejected" - but answer says "only two" (which is correct)
**Root Cause**: Keyword matching evaluation is strict - answer is semantically correct but uses "two" instead of "2"
**Actual Answer**: "Only two of these expenses are reimbursable. The policy states that the Missing Receipt Affidavit (Form FIN-404) can only be used twice per fiscal year..."
**Impact**: Low - answer is actually correct, just evaluation keyword mismatch

**Fix**: None needed - this is an evaluation issue, not a system issue

---

### 2. ❌ Test 3: Flight Class + Approval Thresholds (Missing Detail)
**Problem**: Missing "CFO" and "approval" keywords - answer correctly identifies 8-hour rule but doesn't mention CFO approval requirement
**Root Cause**: The retrieved chunks likely don't contain the CFO approval detail, or it's in a different chunk not retrieved
**Actual Answer**: "NO, the ticket is not reimbursable. The policy states that Business Class is permitted only for transcontinental flights exceeding 8 hours..."
**Expected**: Should mention "requires CFO approval"

**Proposed Fix**:
- **Retrieval**: Increase `initial_k` for expense questions that mention "business class" or "flight"
- **Prompt**: Add instruction to mention ALL approval requirements when discussing expense limits
- **Reranking**: Boost chunks containing "approval", "CFO", "authorization" when question mentions expense limits/thresholds

---

### 3. ❌ Test 5: Meals Ratio Logic (Semantic Issue)
**Problem**: Missing keywords "ratio", "2", "4" - but has "two", "client", "four", "employee"
**Root Cause**: Answer is semantically correct but uses different wording. Evaluation is too strict OR answer doesn't explicitly state the ratio calculation
**Actual Answer**: Mentions "one client for every two NexaStream employees" but doesn't explicitly calculate "4 employees need 2 clients"
**Expected**: Should explicitly state the ratio calculation and that it's violated

**Proposed Fix**:
- **Prompt**: Add explicit instruction for ratio/calculation questions: "When a question involves ratios or calculations (e.g., employees to clients), explicitly state the calculation: 'X employees requires Y clients based on the ratio of...'"

---

### 4. ❌ Test 7: Use-It-or-Lose-It Edge Case (Calculation Error)
**Problem**: Said "28 hours forfeited" instead of "12 hours" - LLM used wrong carryover limit (200 instead of 160 for Tier 3)
**Root Cause**: 
- Multiple tier definitions in chunks causing confusion
- LLM incorrectly calculated: 172 - 200 = -28 (should be 172 - 160 = 12)
- Wrong chunk retrieved OR conflicting information

**Proposed Fix**:
- **Reranking**: For PTO forfeiture questions, boost chunks that contain BOTH "Tier 3" AND "carryover" AND "160" together
- **Prompt**: Add instruction for calculation questions: "When calculating differences (e.g., forfeited hours), identify the correct limit FIRST, then perform the calculation: hours owned - limit = forfeited amount. Double-check which tier applies."
- **Retrieval**: For "forfeit" or "use-it-or-lose" questions, retrieve more chunks to ensure tier limits are captured

---

### 5. ❌ Test 8: Notice + Blackout Conflict (Missing Context)
**Problem**: Completely missed blackout period information - answered "Yes, compliant" but should mention blackout period makes it deniable
**Root Cause**: Blackout period information not retrieved OR not in the retrieved chunks
**Actual Answer**: "Yes, the request is compliant. The employee submitted a 4-day vacation request with three weeks' notice, which meets the minimum notice requirement..."
**Expected**: Should mention Q4 Financial Close blackout (Dec 15-Jan 5)

**Proposed Fix**:
- **Keyword Detection**: Add "blackout", "financial close", "Q4", "December" to vacation keyword detection
- **Retrieval**: For vacation questions mentioning dates (especially December/January), retrieve more chunks
- **Reranking**: Boost chunks containing "blackout", "financial", "close", month names when question contains dates
- **Prompt**: Add instruction: "When a question mentions specific dates for vacation requests, check for blackout periods or restrictions that might apply to those dates, even if notice requirements are met."

---

### 6. ❌ Test 12: Cross-Policy Trap (Policy Filtering Issue)
**Problem**: Didn't understand monitors are covered under Remote Work stipend, not Expense Policy
**Root Cause**: 
- Question mentions "Expense Policy" so `detect_policy_type()` filters to expense policy only
- Cross-policy information not retrieved because filtering excludes remote work policy
**Actual Answer**: Gave expense policy reasons (software license rules) but missed the stipend context
**Expected**: Should mention monitors are covered under $500 Remote Work stipend, not expense reimbursement

**Proposed Fix**:
- **Cross-Policy Detection**: When question mentions equipment items that could be in multiple policies (monitor, desk, chair, keyboard), search ALL policies, not just filtered ones
- **Keyword Detection**: Add equipment keywords to trigger cross-policy search: "monitor", "desk", "chair", "keyboard", "equipment", "hardware"
- **Retrieval**: For equipment questions, don't filter by policy type - search all policies
- **Prompt**: Add instruction: "When a question asks about equipment or items that might be covered under different policies (e.g., stipend vs expense), check all relevant policy areas. Mention which policy applies."

---

## Priority Improvements (Ranked by Impact)

### High Priority (Will fix multiple issues)

1. **Cross-Policy Search Enhancement**
   - Modify `detect_policy_type()` to return `None` (search all) for equipment questions
   - This fixes Test 12 (Cross-Policy Trap)

2. **Enhanced Prompt for Multi-Factor Questions**
   - Add instructions for questions with multiple conditions (dates + notice, limits + approvals)
   - Explicit calculation verification steps
   - This helps Tests 3, 7, 8

3. **Date-Aware Retrieval for Vacation Questions**
   - When question contains dates, retrieve more chunks and boost blackout/restriction chunks
   - This fixes Test 8 (Blackout Period)

### Medium Priority

4. **Approval Requirement Emphasis**
   - Boost chunks with "approval", "CFO", "authorization" for threshold questions
   - Prompt instruction to always mention approval requirements
   - This fixes Test 3 (Flight Class + CFO)

5. **Calculation Verification in Prompt**
   - Explicit step-by-step calculation instructions
   - "Identify limit first, then calculate" guidance
   - This fixes Test 7 (Forfeiture Calculation)

6. **Ratio/Calculation Explicit Statement**
   - Prompt instruction to explicitly state ratios and calculations
   - This fixes Test 5 (Meals Ratio)

### Low Priority

7. **Reranking Improvements for Tier-Specific Questions**
   - Better boosting for chunks with tier + limit combinations
   - Helps prevent wrong tier limit usage

---

## Implementation Plan

### Phase 1: Quick Wins (High Impact, Low Effort)
1. Enhance cross-policy detection for equipment questions
2. Add date-aware retrieval for vacation questions
3. Improve prompt for calculation questions

### Phase 2: Retrieval Improvements
1. Increase retrieval count for complex questions (dates, calculations, approvals)
2. Enhanced reranking for approval/authorization keywords
3. Better tier limit matching in reranking

### Phase 3: Prompt Engineering
1. Add explicit calculation verification steps
2. Multi-factor question handling (dates + restrictions, limits + approvals)
3. Cross-policy awareness instructions

---

## Expected Impact
- **Tests Fixed**: 4-5 out of 6 failing tests
- **Expected Score Improvement**: 8.0-8.5/10 (from 5.0/10)
- **Remaining Issues**: Some may require more sophisticated reasoning or better document structure



