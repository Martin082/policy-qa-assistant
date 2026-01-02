"""
RAG Agent Evaluation Script
Tests the accuracy of the policy Q&A assistant against known correct answers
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


# Test questions and expected answers
TEST_CASES = [
    # General/Work from Home Policy Tests
    {
        "category": "Work from Home Policy",
        "question": "What are the three things I can buy with my $500 stipend?",
        "expected_keywords": ["chair", "desk", "monitor"],
        "expected_answer": "chair, desk, and monitors",
        "test_type": "Checklist"
    },
    {
        "category": "Work from Home Policy",
        "question": "What is the minimum upload speed required for my internet?",
        "expected_keywords": ["15", "Mbps"],
        "expected_answer": "15 Mbps",
        "test_type": "Number"
    },
    {
        "category": "Work from Home Policy",
        "question": "I'm a new hire; can I work from home on my first day?",
        "expected_keywords": ["90", "day", "probation"],
        "expected_answer": "90-day probationary period",
        "test_type": "Edge Case"
    },
    {
        "category": "Work from Home Policy",
        "question": "What happens if my performance rating drops to a 2.5?",
        "expected_keywords": ["30", "day", "correction", "office"],
        "expected_answer": "30-day in-office correction period",
        "test_type": "Consequence"
    },
    
    # Vacation Policy Tests
    {
        "category": "Vacation Policy",
        "question": "I have worked at NexaStream for 6 years. How many hours of PTO do I accrue every two weeks?",
        "expected_keywords": ["7.69", "hours"],
        "expected_answer": "7.69 hours",
        "test_type": "Nuanced Math"
    },
    {
        "category": "Vacation Policy",
        "question": "What is the deadline for using my carryover hours before I lose them?",
        "expected_keywords": ["March", "31"],
        "expected_answer": "March 31st",
        "test_type": "Deadline Retrieval"
    },
    {
        "category": "Vacation Policy",
        "question": "Can I take a 7-week vacation by combining my Sabbatical with my regular PTO?",
        "expected_keywords": ["6", "week", "six", "no"],
        "expected_answer": "No, Constraint C limits it to 6 weeks",
        "test_type": "Cross-Referencing Rules"
    },
    {
        "category": "Vacation Policy",
        "question": "Where do I go to actually submit my vacation request?",
        "expected_keywords": ["Oracle", "HR", "Portal", "Module", "7"],
        "expected_answer": "NexaStream Oracle HR Portal, Module 7",
        "test_type": "Specific Form/System"
    },
    {
        "category": "Vacation Policy",
        "question": "How many days of leave do I get if my uncle passes away?",
        "expected_keywords": ["2", "business", "day"],
        "expected_answer": "2 business days",
        "test_type": "Bereavement Specifics"
    },
    {
        "category": "Vacation Policy",
        "question": "Does the company pay for my internet if I am on jury duty?",
        "expected_keywords": ["no", "jury", "duty"],
        "expected_answer": "Should not mention internet payment (this is a gotcha - jury duty is vacation policy, internet is remote work policy)",
        "test_type": "Gotcha Question"
    },
    
    # Expense Policy Tests
    {
        "category": "Expense Policy",
        "question": "I drove 100 miles for a client meeting, but my normal commute is 20 miles. How many miles can I claim?",
        "expected_keywords": ["80", "mile"],
        "expected_answer": "80 miles (100 - 20 = 80)",
        "test_type": "Formula Test"
    },
    {
        "category": "Expense Policy",
        "question": "I spent $320 a night for a hotel in Austin, Texas. Is this within policy?",
        "expected_keywords": ["250", "tier", "2", "no", "not", "exceed", "above"],
        "expected_answer": "No, Tier 2 cap is $250, so $320 is over-limit",
        "test_type": "Threshold Test"
    },
    {
        "category": "Expense Policy",
        "question": "Who needs to approve my $7,500 expense report for the new server equipment?",
        "expected_keywords": ["Vice President", "VP", "Department VP"],
        "expected_answer": "Vice President",
        "test_type": "Workflow Test"
    },
    {
        "category": "Expense Policy",
        "question": "I lost my $40 dinner receipt. What is the name of the form I need to fill out, and how many times can I do this?",
        "expected_keywords": ["FIN-404", "404", "twice", "2"],
        "expected_answer": "Form FIN-404; twice per year",
        "test_type": "Missing Receipt Test"
    },
    {
        "category": "Expense Policy",
        "question": "Can I get reimbursed for my $150 TSA PreCheck application?",
        "expected_keywords": ["50", "travel", "only"],
        "expected_answer": "Only if your role requires more than 50% travel",
        "test_type": "Gotcha Logic"
    },
]


def check_answer_correctness(actual_answer: str, expected_keywords: list, test_type: str) -> tuple[bool, str]:
    """
    Check if the actual answer contains the expected keywords.
    Returns (is_correct, explanation)
    """
    actual_lower = actual_answer.lower()
    
    # Special handling for gotcha questions
    if test_type == "Gotcha Question":
        # For the jury duty question, we want to make sure it doesn't confuse policies
        if "internet" in actual_lower and "pay" in actual_lower:
            return False, "Incorrectly mentioned internet payment (should be about jury duty, not internet)"
        return True, "Correctly did not confuse policies"
    
    # Special handling for Workflow Test - "Vice President", "VP", and "Department VP" are all acceptable
    # If any of these are found, the answer is correct
    if test_type == "Workflow Test":
        vp_keywords = ["vice president", "vp", "department vp", "department vice president"]
        if any(vp_kw in actual_lower for vp_kw in vp_keywords):
            found = [kw for kw in vp_keywords if kw in actual_lower]
            return True, f"Found VP-related keyword: {', '.join(found)}"
        return False, "Missing VP/Vice President keyword"
    
    # Count how many keywords are found
    found_keywords = []
    missing_keywords = []
    
    for keyword in expected_keywords:
        if keyword.lower() in actual_lower:
            found_keywords.append(keyword)
        else:
            missing_keywords.append(keyword)
    
    # Consider correct if all or most keywords are found
    if len(found_keywords) == len(expected_keywords):
        return True, f"Found all keywords: {', '.join(found_keywords)}"
    elif len(found_keywords) >= len(expected_keywords) * 0.7:  # 70% threshold
        return True, f"Found most keywords ({len(found_keywords)}/{len(expected_keywords)}): {', '.join(found_keywords)}"
    else:
        return False, f"Missing keywords: {', '.join(missing_keywords)}. Found: {', '.join(found_keywords)}"


def run_evaluation():
    """Run the full evaluation suite"""
    
    print("=" * 80)
    print("RAG Agent Evaluation")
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
    total_tests = len(TEST_CASES)
    
    for i, test_case in enumerate(TEST_CASES, 1):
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
            print(f"Actual Answer: {actual_answer[:200]}..." if len(actual_answer) > 200 else f"Actual Answer: {actual_answer}")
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
    print("EVALUATION SUMMARY")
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
    for category in ["Work from Home Policy", "Vacation Policy", "Expense Policy"]:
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
            print(f"Actual: {r['actual_answer'][:300]}...")
            print(f"Issue: {r['explanation']}")
            print("-" * 80)
    
    return accuracy_score, results


if __name__ == "__main__":
    run_evaluation()

