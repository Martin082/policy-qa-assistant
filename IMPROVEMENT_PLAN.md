# RAG Agent Improvement Plan
Based on Evaluation Results (Current Score: 8.0/10, 80% accuracy)

## Executive Summary

The agent performs excellently on Work from Home and Vacation policies (100% accuracy) but struggles significantly with Expense Policy questions (40% accuracy). The main issues are:

1. **Logical Reasoning Failures**: Can't perform simple comparisons ($320 vs $250)
2. **Conditional Logic Errors**: Answers "Yes" when it should say "Only if..."
3. **Mathematical Operations**: Struggles with threshold checks and comparisons

---

## Priority 1: Fix Prompt Engineering (QUICK WIN - High Impact)

### Problem
The current prompt doesn't explicitly instruct the LLM to:
- Perform mathematical comparisons
- Handle conditional statements carefully
- Double-check numbers against thresholds

### Solution: Enhanced Prompt Template

**Current Prompt Issues:**
- Too generic - doesn't emphasize logic checking
- No explicit instruction for mathematical comparisons
- Doesn't warn about conditional answers

**Improved Prompt Should Include:**
1. **Explicit Comparison Instructions**: "If the question asks about amounts, thresholds, or limits, compare the numbers carefully. If a value exceeds a limit, state that it's over/not allowed."
2. **Conditional Statement Handling**: "If the policy has conditions (like 'only if', 'unless', 'requires'), make sure your answer reflects those conditions accurately."
3. **Step-by-Step Reasoning**: "Think through the answer step by step: (1) Identify relevant numbers, (2) Compare if needed, (3) Check for conditions, (4) Provide answer."

### Implementation Steps:
1. Rewrite `prompt_template` in `create_qa_chain()` function
2. Add explicit examples in the prompt for threshold questions
3. Add reasoning instructions for conditional logic
4. Test with the 3 failed questions

**Expected Impact**: Should fix 2-3 of the failed tests immediately
**Estimated Time**: 1-2 hours
**Difficulty**: Easy

---

## Priority 2: Improve Retrieval for Expense Policies (MEDIUM IMPACT)

### Problem
Expense Policy has only 40% accuracy vs 100% for other policies. Possible causes:
- Expense policy documents might have more complex structure
- Chunks might be splitting important information (like thresholds with their amounts)
- Policy type detection might not be working well for expense questions

### Solution A: Increase Retrieval for Expense Questions

**Current**: Retrieves 15 chunks → reranks to 10

**Proposed**: 
- Detect if question is about expenses
- If expense-related: Retrieve 20 chunks → rerank to 12-15
- Keep more context to ensure threshold information isn't missed

**Implementation**:
```python
# In retrieve_and_rerank function
if policy_type_filter == "expense":
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 20})
    top_k = 15  # Keep more chunks for expense policies
else:
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 15})
    top_k = 10
```

**Expected Impact**: +10-15% improvement on expense questions
**Estimated Time**: 30 minutes
**Difficulty**: Easy

### Solution B: Improve Chunk Overlap for Expense Documents

**Current**: 160 character overlap (20% of 800 char chunks)

**Proposed**: 
- For expense policies: Increase overlap to 240 characters (30%)
- This ensures threshold information stays together across chunks

**Implementation**:
- When creating chunks, detect if document is expense policy
- Use larger overlap for expense documents
- Requires rebuilding vector store

**Expected Impact**: +5-10% improvement
**Estimated Time**: 1 hour (including rebuild)
**Difficulty**: Medium

---

## Priority 3: Add Explicit Logic Instructions in Prompt (HIGH IMPACT)

### Problem
The agent can't perform simple mathematical comparisons. For example:
- Question: "Is $320 within $250 limit?" → Answers "Yes" instead of "No"

### Solution: Add Structured Reasoning Prompt

Create a two-part prompt:
1. **Reasoning Step**: Ask LLM to first identify and compare relevant numbers
2. **Answer Step**: Then provide the final answer based on reasoning

**Example Enhanced Prompt Structure**:
```
You are a policy assistant. Follow these steps:

STEP 1 - IDENTIFY:
- What numbers/amounts are mentioned in the question?
- What limits/thresholds are mentioned in the context?
- Are there any conditions or requirements?

STEP 2 - COMPARE (if applicable):
- If question asks "Is X within policy?" or "Can I claim Y?"
- Compare the number in question with the limit/threshold
- Calculate: Is X > limit? If yes, answer is "No, it exceeds the limit"

STEP 3 - CHECK CONDITIONS:
- Does the policy say "only if", "unless", "requires"?
- If yes, your answer must reflect that condition

STEP 4 - ANSWER:
- Provide clear answer based on steps 1-3
- If amount exceeds limit, clearly state it's over/not allowed
- If conditional, start with "Only if..." or "Yes, but only if..."
```

**Implementation**:
- Rewrite prompt_template in `create_qa_chain()`
- Test extensively with threshold and conditional questions

**Expected Impact**: Should fix the threshold test and conditional logic tests
**Estimated Time**: 2-3 hours
**Difficulty**: Medium

---

## Priority 4: Add Post-Processing Validation (MEDIUM IMPACT)

### Problem
The LLM sometimes gives logically inconsistent answers (says "Yes" but mentions a condition that would make it "No")

### Solution: Add Answer Validation Function

Create a validation step that checks:
1. If question asks "Is X within limit Y?" and answer says "Yes" → verify X < Y
2. If policy has conditional ("only if...") but answer is unconditional "Yes" → flag for review
3. If answer contains numbers → verify they match what's in context

**Implementation**:
```python
def validate_answer(question: str, answer: str, context: str) -> str:
    """
    Validate answer for logical consistency and add corrections if needed.
    """
    question_lower = question.lower()
    answer_lower = answer.lower()
    
    # Check for threshold comparisons
    if "within policy" in question_lower or "is this" in question_lower:
        # Extract numbers and check logic
        # If answer says "yes" but numbers don't add up, add correction
    
    # Check for conditional statements
    if "only if" in context.lower() or "unless" in context.lower():
        if answer_lower.startswith("yes") and "only" not in answer_lower:
            # Answer should reflect condition
            return add_condition_to_answer(answer, context)
    
    return answer
```

**Expected Impact**: Catches 1-2 logical errors per session
**Estimated Time**: 3-4 hours
**Difficulty**: Hard

---

## Priority 5: Improve Context Selection (LOW-MEDIUM IMPACT)

### Problem
Sometimes relevant chunks might be getting filtered out or ranked too low, especially for complex expense questions

### Solution: Multi-Stage Retrieval

Instead of single retrieval → rerank, use:
1. **Broad Retrieval**: Get 20 chunks
2. **Coarse Filtering**: Filter by policy type and basic relevance
3. **Fine Reranking**: Use enhanced similarity (current method)
4. **Diversity Filtering**: Ensure chunks aren't all from same section (add diversity)

**Implementation**:
```python
def multi_stage_retrieval(question: str, vectorstore, policy_type):
    # Stage 1: Broad retrieval
    chunks = vectorstore.as_retriever(search_kwargs={"k": 20}).invoke(question)
    
    # Stage 2: Filter by policy type
    if policy_type:
        chunks = [c for c in chunks if c.metadata.get('policy_type') == policy_type]
    
    # Stage 3: Rerank with keyword boosting (existing)
    reranked = rerank_chunks(question, chunks, embeddings, top_k=12)
    
    # Stage 4: Add diversity (ensure chunks from different sections)
    diverse_chunks = add_diversity(reranked, max_per_section=3)
    
    return diverse_chunks
```

**Expected Impact**: +5-10% improvement, especially for complex questions
**Estimated Time**: 4-5 hours
**Difficulty**: Hard

---

## Priority 6: Add Query Expansion for Expense Questions (MEDIUM IMPACT)

### Problem
Expense questions often need multiple related chunks (threshold + calculation + conditions)

### Solution: Expand Query with Related Terms

For expense questions, expand the query to include:
- Original question
- Related terms: "limit", "threshold", "maximum", "cap", "allowable"
- Specific amounts mentioned: Extract numbers and search for related limits

**Example**:
- Original: "Is $320 within policy for Austin hotel?"
- Expanded: ["hotel", "Austin", "320", "limit", "threshold", "cap", "Tier 2", "policy"]

**Implementation**:
```python
def expand_expense_query(question: str) -> str:
    """Expand query with related expense terms"""
    expense_terms = ["limit", "threshold", "cap", "maximum", "allowable", "policy"]
    question_terms = question.split()
    
    # Add expense-related terms if not present
    expanded = question
    for term in expense_terms:
        if term not in question.lower():
            expanded += f" {term}"
    
    return expanded
```

**Expected Impact**: +5-8% improvement on expense questions
**Estimated Time**: 2-3 hours
**Difficulty**: Medium

---

## Priority 7: Create Expense-Specific Prompt Template (MEDIUM IMPACT)

### Problem
Expense questions have different patterns than other policies (more logic, comparisons, calculations)

### Solution: Conditional Prompt Selection

Use different prompts based on policy type:
- **Expense questions**: Prompt emphasizes comparisons, thresholds, calculations
- **Vacation questions**: Prompt emphasizes dates, deadlines, eligibility
- **Work from Home**: Prompt emphasizes requirements, standards

**Implementation**:
```python
def get_prompt_template(policy_type: str) -> str:
    if policy_type == "expense":
        return EXPENSE_PROMPT_TEMPLATE  # Emphasizes logic, comparisons
    elif policy_type == "vacation":
        return VACATION_PROMPT_TEMPLATE  # Emphasizes dates, eligibility
    else:
        return DEFAULT_PROMPT_TEMPLATE
```

**Expected Impact**: +10-15% improvement on expense questions
**Estimated Time**: 3-4 hours
**Difficulty**: Medium

---

## Implementation Roadmap

### Phase 1: Quick Wins (Target: 8.5/10)
**Timeline: 1-2 days**

1. ✅ Priority 1: Enhanced prompt with comparison instructions
2. ✅ Priority 2A: Increase retrieval for expense questions
3. ✅ Priority 7: Expense-specific prompt template

**Expected Result**: Fix threshold test, improve expense accuracy to ~60%

### Phase 2: Logic Improvements (Target: 9.0/10)
**Timeline: 3-5 days**

1. ✅ Priority 3: Structured reasoning prompt
2. ✅ Priority 6: Query expansion for expenses
3. ✅ Test and iterate on prompt improvements

**Expected Result**: Fix conditional logic test, improve expense accuracy to ~75%

### Phase 3: Advanced Improvements (Target: 9.5/10)
**Timeline: 1-2 weeks**

1. ✅ Priority 4: Answer validation
2. ✅ Priority 5: Multi-stage retrieval
3. ✅ Priority 2B: Improved chunk overlap
4. ✅ Comprehensive testing and fine-tuning

**Expected Result**: Expense accuracy to ~85-90%, overall to 9.5/10

---

## Metrics to Track

After each phase, rerun evaluation and track:
1. **Overall accuracy** (target: 9.5/10)
2. **Expense Policy accuracy** (target: 85%+)
3. **Threshold/Comparison questions** (target: 100%)
4. **Conditional logic questions** (target: 100%)
5. **Response time** (ensure improvements don't slow down significantly)

---

## Quick Start: First Implementation

**Start with Priority 1** - it's the fastest win:

1. Open `policy_qa_assistant.py`
2. Find the `prompt_template` in `create_qa_chain()` function (around line 230)
3. Replace with enhanced prompt that includes:
   - Explicit comparison instructions
   - Conditional logic handling
   - Step-by-step reasoning

This single change should improve the score from 8.0 to ~8.5/10.

---

## Notes

- **Don't rebuild vector store** unless changing chunk size/overlap
- **Test incrementally** - implement one priority at a time and test
- **Focus on expense policies** - that's where 60% of errors occur
- **Prompt engineering is key** - most issues are LLM reasoning, not retrieval

---

## Estimated Total Effort

- **Phase 1**: 8-12 hours → Score: 8.5/10
- **Phase 2**: 15-20 hours → Score: 9.0/10  
- **Phase 3**: 30-40 hours → Score: 9.5/10

**Total**: ~50-70 hours to reach 9.5/10 accuracy

