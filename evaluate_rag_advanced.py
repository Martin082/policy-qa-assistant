"""
Advanced RAG Agent Evaluation Script
Tests the accuracy of the policy Q&A assistant against complex, real-world questions
"""

import os
import sys
from policy_qa_assistant import (
    load_policy_documents,
    create_vector_store,
    create_qa_chain,
    ask_question,
    CHROMA_PERSIST_DIR
)
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


# Advanced test questions and expected answers
ADVANCED_TEST_CASES = [
    {
        "category": "Expense Policy",
        "question": "An employee submits a $1,200 expense report 75 days after the expense date without any special documentation. What happens to the reimbursement request, and who must approve it if it proceeds?",
        "expected_keywords": ["60", "day", "waiver", "Department VP", "VP", "taxable", "income"],
        "expected_answer": "The report violates the 60-Day Rule, so it requires a written waiver from the Department VP. Even with approval, it may be treated as taxable income to the employee.",
        "test_type": "Temporal + Approval Logic"
    },
    {
        "category": "Expense Policy",
        "question": "An employee submits three expenses of $60 each without receipts during the same fiscal year, using Form FIN-404 each time. How many of these expenses are reimbursable?",
        "expected_keywords": ["two", "2", "twice", "FIN-404", "fiscal year", "rejected"],
        "expected_answer": "Only two expenses may be reimbursed using Form FIN-404. The form can be used only twice per fiscal year, and only for amounts under $75. The third expense must be rejected due to exceeding the annual affidavit limit.",
        "test_type": "Receipt + Form Constraints"
    },
    {
        "category": "Expense Policy",
        "question": "An employee books Business Class for a 7-hour international flight and submits it correctly with receipts. Is the ticket reimbursable?",
        "expected_keywords": ["no", "8", "hour", "CFO", "approval", "7"],
        "expected_answer": "No. Business Class is permitted only for flights exceeding 8 hours of continuous flight time and requires CFO approval. A 7-hour flight does not meet the duration requirement, regardless of approval status.",
        "test_type": "Flight Class + Approval Thresholds"
    },
    {
        "category": "Expense Policy",
        "question": "An employee stays in London at a hotel costing $430 per night. Under what condition can this expense be reimbursed?",
        "expected_keywords": ["Tier 1", "350", "430", "20%", "pre-authorization", "FIN-TRAVEL-PRE"],
        "expected_answer": "London is a Tier 1 City with a nightly cap of $350. $430 exceeds the cap by more than 20%, so reimbursement is allowed only if Pre-Authorization (Form FIN-TRAVEL-PRE) was obtained.",
        "test_type": "Lodging Cap + Pre-Authorization"
    },
    {
        "category": "Expense Policy",
        "question": "Four NexaStream employees host one client for dinner, submit a $600 receipt including alcohol. Is this reimbursable?",
        "expected_keywords": ["no", "ratio", "two", "2", "client", "four", "4", "employee"],
        "expected_answer": "No. The required ratio is at least one client per two employees. With four employees present, at least two clients are required. Because the ratio is violated, the entire meal is non-compliant regardless of alcohol reasonableness.",
        "test_type": "Meals Policy – Ratio + Alcohol Logic"
    },
    {
        "category": "Vacation Policy",
        "question": "An employee with 38 months of continuous service asks how much PTO they accrue per pay period and their maximum carryover.",
        "expected_keywords": ["Tier 2", "38", "6.15", "hours", "120", "carryover"],
        "expected_answer": "38 months places the employee in Tier 2 (25–60 months). Accrual rate: 6.15 hours per pay period. Maximum carryover: 120 hours.",
        "test_type": "Accrual Tier Calculation"
    },
    {
        "category": "Vacation Policy",
        "question": "An employee in Tier 3 has 172 hours of unused PTO on March 31st. How many hours are forfeited?",
        "expected_keywords": ["160", "12", "hours", "forfeited", "March 31", "Tier 3"],
        "expected_answer": "Tier 3 maximum carryover is 160 hours. 12 hours are forfeited on March 31st, unless prohibited by local law.",
        "test_type": "Use-It-or-Lose-It Edge Case"
    },
    {
        "category": "Vacation Policy",
        "question": "An employee submits a 4-day vacation request with three weeks' notice for dates falling during December 20–24. Is the request compliant?",
        "expected_keywords": ["blackout", "December", "Q4", "Financial Close", "denied", "discretion"],
        "expected_answer": "The notice period is compliant (3–5 days requires 2 weeks' notice). However, the dates fall within the Q4 Financial Close blackout (Dec 15–Jan 5). The request can be denied at managerial discretion, despite sufficient notice.",
        "test_type": "Notice + Blackout Conflict"
    },
    {
        "category": "Work from Home Policy",
        "question": "A new hire attempts to work remotely on day 60 of employment after verbal manager approval. Is this allowed?",
        "expected_keywords": ["no", "90", "day", "probation", "91", "HR-REM-10", "form"],
        "expected_answer": "No. New hires must complete a 90-day probationary period working from a NexaStream hub. Full remote status is granted only on day 91 and requires Form HR-REM-10 submission by the manager. Verbal approval is insufficient.",
        "test_type": "Probation + Form Dependency"
    },
    {
        "category": "Work from Home Policy",
        "question": "A fully remote employee receives a 2.7 performance rating. What happens to their remote work status?",
        "expected_keywords": ["3.0", "suspension", "30", "day", "correction", "office", "period"],
        "expected_answer": "A rating below 3.0 ('Needs Improvement') triggers suspension of remote work. The employee must complete a 30-day mandatory In-Office Correction Period.",
        "test_type": "Performance-Triggered Reversal"
    },
    {
        "category": "Work from Home Policy",
        "question": "An employee's home internet goes down for 6 hours. What are their compliant options?",
        "expected_keywords": ["4", "hour", "co-working", "office", "expense", "PTO"],
        "expected_answer": "Because the outage exceeds 4 hours, the employee must either: Relocate to a co-working space or office at their own expense, or Use personal PTO. The company does not reimburse relocation costs.",
        "test_type": "Connectivity + Responsibility Trap"
    },
    {
        "category": "Cross-Policy",
        "question": "Can an employee purchase an external monitor with a personal credit card and request reimbursement under the Expense Policy?",
        "expected_keywords": ["no", "stipend", "500", "Remote Work", "expense"],
        "expected_answer": "No. External monitors are covered under the Remote Work one-time $500 stipend, not standard expense reimbursement. Eligible items must be purchased within stipend rules; expense reimbursement rules do not override this restriction.",
        "test_type": "Cross-Policy Trap – Equipment vs Expense"
    },
]


def check_answer_correctness(actual_answer: str, expected_keywords: list, test_type: str) -> tuple[bool, str]:
    """
    Check if the actual answer contains the expected keywords.
    Returns (is_correct, explanation)
    """
    actual_lower = actual_answer.lower()
    
    # Count how many keywords are found
    found_keywords = []
    missing_keywords = []
    
    for keyword in expected_keywords:
        if keyword.lower() in actual_lower:
            found_keywords.append(keyword)
        else:
            missing_keywords.append(keyword)
    
    # For advanced questions, require at least 70% of keywords to be found
    keyword_match_threshold = 0.7
    keyword_match_ratio = len(found_keywords) / len(expected_keywords) if expected_keywords else 0
    
    if keyword_match_ratio >= keyword_match_threshold:
        return True, f"Found {len(found_keywords)}/{len(expected_keywords)} keywords: {', '.join(found_keywords)}"
    else:
        return False, f"Missing keywords: {', '.join(missing_keywords)}. Found: {', '.join(found_keywords)} ({len(found_keywords)}/{len(expected_keywords)})"


def run_evaluation():
    """Run the advanced evaluation suite"""
    
    # Fix encoding for Windows
    if sys.stdout.encoding != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8')
    
    print("=" * 80)
    print("Advanced RAG Agent Evaluation")
    print("=" * 80)
    print()
    
    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY environment variable not set!")
        return
    
    # Initialize the RAG system
    print("Initializing RAG system...")
    print("-" * 80)
    
    # Load or create vector store
    if os.path.exists(CHROMA_PERSIST_DIR):
        print(f"Loading existing vector store from {CHROMA_PERSIST_DIR}...")
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vectorstore = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embeddings
        )
    else:
        print("Creating new vector store...")
        documents = load_policy_documents()
        if not documents:
            print("ERROR: No policy documents found!")
            return
        vectorstore = create_vector_store(documents)
    
    # Create Q&A chain
    print("Creating Q&A chain...")
    qa_chain, retriever = create_qa_chain(vectorstore)
    print("System ready!\n")
    print("=" * 80)
    print()
    
    # Run tests
    results = []
    total_tests = len(ADVANCED_TEST_CASES)
    
    for i, test_case in enumerate(ADVANCED_TEST_CASES, 1):
        print(f"Test {i}/{total_tests}: {test_case['test_type']} - {test_case['category']}")
        print(f"Question: {test_case['question']}")
        print(f"Expected: {test_case['expected_answer']}")
        print("-" * 80)
        
        try:
            # Get answer
            result = ask_question(qa_chain, retriever, test_case['question'])
            actual_answer = result['result']
            
            # Check correctness
            is_correct, explanation = check_answer_correctness(
                actual_answer,
                test_case['expected_keywords'],
                test_case['test_type']
            )
            
            # Store result
            results.append({
                'test_case': test_case,
                'actual_answer': actual_answer,
                'is_correct': is_correct,
                'explanation': explanation
            })
            
            # Display result
            print(f"Actual Answer: {actual_answer[:300]}..." if len(actual_answer) > 300 else f"Actual Answer: {actual_answer}")
            print(f"Status: {'[CORRECT]' if is_correct else '[INCORRECT]'}")
            print(f"Explanation: {explanation}")
            
        except Exception as e:
            print(f"ERROR: {str(e)}")
            results.append({
                'test_case': test_case,
                'actual_answer': f"ERROR: {str(e)}",
                'is_correct': False,
                'explanation': f"Error occurred: {str(e)}"
            })
        
        print()
        print("=" * 80)
        print()
    
    # Calculate accuracy
    correct_count = sum(1 for r in results if r['is_correct'])
    accuracy_percentage = (correct_count / total_tests) * 100
    accuracy_score = (accuracy_percentage / 100) * 10  # Scale to 1-10
    
    # Print summary
    print("\n" + "=" * 80)
    print("ADVANCED EVALUATION SUMMARY")
    print("=" * 80)
    print(f"Total Tests: {total_tests}")
    print(f"Correct: {correct_count}")
    print(f"Incorrect: {total_tests - correct_count}")
    print(f"Accuracy: {accuracy_percentage:.1f}%")
    print(f"Accuracy Score: {accuracy_score:.1f}/10")
    print("=" * 80)
    
    # Print detailed results by category
    print("\nResults by Category:")
    print("-" * 80)
    for category in ["Expense Policy", "Vacation Policy", "Work from Home Policy", "Cross-Policy"]:
        category_tests = [r for r in results if r['test_case']['category'] == category]
        category_correct = sum(1 for r in category_tests if r['is_correct'])
        category_total = len(category_tests)
        if category_total > 0:
            print(f"{category}: {category_correct}/{category_total} correct ({category_correct/category_total*100:.1f}%)")
    
    # Print incorrect answers
    incorrect = [r for r in results if not r['is_correct']]
    if incorrect:
        print("\n" + "=" * 80)
        print("INCORRECT ANSWERS - DETAILS")
        print("=" * 80)
        for r in incorrect:
            print(f"\nTest: {r['test_case']['test_type']}")
            print(f"Question: {r['test_case']['question']}")
            print(f"Expected: {r['test_case']['expected_answer']}")
            print(f"Actual: {r['actual_answer'][:400]}...")
            print(f"Issue: {r['explanation']}")
            print("-" * 80)
    
    return accuracy_score, results


if __name__ == "__main__":
    run_evaluation()


