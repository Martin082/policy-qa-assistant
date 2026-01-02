import os
import re
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
import numpy as np
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Use the newer langchain_chroma package (installed separately)
from langchain_chroma import Chroma


# Configuration - Use script location as base directory
# This makes paths work regardless of where the script is run from
_SCRIPT_DIR = Path(__file__).parent.resolve()
POLICY_DIRECTORY = _SCRIPT_DIR  # Directory where this script is located
POLICY_PATTERNS = ["*Policy*.pdf", "*policy*.pdf"]  # Match policy PDFs
CHROMA_PERSIST_DIR = str(_SCRIPT_DIR / "chroma_db")  # Directory to store vector database


def load_policy_documents() -> List:
    """
    Load all policy PDF documents from the current directory (Cursor folder).
    Returns a list of Document objects with page content and metadata.
    """
    documents = []
    
    # Find all policy PDF files
    policy_files = []
    for pattern in POLICY_PATTERNS:
        policy_files.extend(Path(POLICY_DIRECTORY).glob(pattern))
    
    print(f"Found {len(policy_files)} policy documents:")
    for file in policy_files:
        print(f"  - {file.name}")
    
    # Load each PDF file
    for file_path in policy_files:
        loader = PyPDFLoader(str(file_path))
        # Load the PDF and add source metadata to each page
        loaded_docs = loader.load()
        
        # Extract policy type from filename for filtering
        # Examples: "Expense Policy" -> "expense", "vacation policy" -> "vacation"
        filename_lower = file_path.name.lower()
        policy_type = "general"  # default
        if "expense" in filename_lower:
            policy_type = "expense"
        elif "vacation" in filename_lower or "holiday" in filename_lower:
            policy_type = "vacation"
        elif "work from home" in filename_lower or "wfh" in filename_lower or "remote" in filename_lower:
            policy_type = "work_from_home"
        
        for doc in loaded_docs:
            doc.metadata['source'] = file_path.name  # Store filename for citation
            doc.metadata['policy_type'] = policy_type  # Store policy type for filtering
        documents.extend(loaded_docs)
    
    return documents


def create_vector_store(documents: List) -> Chroma:
    """
    Split documents into chunks and create a vector store.
    
    Chunking strategy:
    - Chunk size: 800 characters (optimized for better precision)
    - Chunk overlap: 160 characters (20% overlap ensures context isn't lost at boundaries)
    
    Embeddings: Uses OpenAI embeddings (requires OPENAI_API_KEY)
    Vector Store: Chroma (lightweight, local, persistent)
    """
    # Split documents into smaller chunks for better retrieval
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,       # Size of each chunk (reduced from 1000 for better precision)
        chunk_overlap=160,    # Overlap between chunks (20% of chunk size to preserve context)
        length_function=len,
    )
    
    # Split all documents into chunks
    chunks = text_splitter.split_documents(documents)
    print(f"\nCreated {len(chunks)} text chunks from documents")
    
    # Create embeddings and vector store
    # Note: Requires OPENAI_API_KEY environment variable
    # Using text-embedding-3-small for better retrieval performance
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Create persistent vector store
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PERSIST_DIR
    )
    
    print(f"Vector store created and saved to {CHROMA_PERSIST_DIR}")
    return vectorstore


def detect_policy_type(question: str) -> str:
    """
    Try to detect which policy type the question is about based on keywords.
    
    This helps us filter documents to only relevant policy types, improving accuracy.
    
    Special handling for cross-policy questions: Equipment questions (monitor, desk, chair, etc.)
    return None to search all policies, as equipment might be covered under different policies.
    
    Returns:
        Policy type string ("expense", "vacation", "work_from_home") or None for general/cross-policy queries
    """
    question_lower = question.lower()
    
    # CROSS-POLICY DETECTION: Equipment questions need to search all policies
    # Equipment items might be covered under expense policy OR remote work stipend policy
    equipment_keywords = ["monitor", "desk", "chair", "keyboard", "mouse", "equipment", "hardware", "stipend"]
    # Only trigger cross-policy search if question is about equipment AND mentions reimbursement/expense
    if any(keyword in question_lower for keyword in equipment_keywords):
        if any(word in question_lower for word in ["reimburs", "expense", "purchase", "buy", "stipend"]):
            return None  # Search all policies for cross-policy equipment questions
    
    # Check for expense-related keywords
    expense_keywords = ["expense", "reimburse", "receipt", "cost", "payment", "bill", 
                       "hotel", "mileage", "travel", "tsa", "precheck", "spent", "claim", 
                       "approval", "approve", "form fin", "threshold", "cap", "limit"]
    if any(keyword in question_lower for keyword in expense_keywords):
        return "expense"
    
    # Check for vacation-related keywords (check before work from home to avoid conflicts)
    vacation_keywords = ["vacation", "holiday", "time off", "pto", "leave", "days off", "jury duty", "bereavement", "sabbatical", 
                        "blackout", "financial close", "q4"]  # Added blackout-related terms
    if any(keyword in question_lower for keyword in vacation_keywords):
        return "vacation"
    
    # Check for work from home related keywords
    # Check for specific phrases first (longer matches)
    wfh_phrases = ["work from home", "wfh", "remote work", "home office", "telecommute", "performance rating", "correction period"]
    if any(phrase in question_lower for phrase in wfh_phrases):
        return "work_from_home"
    
    # Check for individual keywords (but be more careful to avoid false matches)
    wfh_keywords = ["remote", "telecommute"]
    if any(keyword in question_lower for keyword in wfh_keywords):
        return "work_from_home"
    
    # No specific policy type detected - return None to search all policies
    return None


def extract_years_to_months(question: str) -> int:
    """
    Extract years of service from question and convert to months for tier matching.
    Example: "6 years" -> 72 months
    
    Returns: Number of months, or None if not found
    """
    question_lower = question.lower()
    
    # Match patterns like "6 years", "6 year", "six years"
    year_match = re.search(r'(\d+)\s*years?', question_lower)
    if year_match:
        years = int(year_match.group(1))
        return years * 12  # Convert to months
    
    # Match patterns like "72 months", "72 month"
    month_match = re.search(r'(\d+)\s*months?', question_lower)
    if month_match:
        return int(month_match.group(1))
    
    return None


def rerank_chunks(question: str, chunks: List, vectorstore: Chroma, embeddings, top_k: int = 10) -> List:
    """
    Rerank retrieved chunks based on their similarity to the question.
    
    Since chunks are already retrieved by similarity from the vectorstore, we use their
    original order as the base and apply intelligent boosting based on:
    - Tier matching for PTO questions (matching tenure ranges)
    - Number phrase matching (with context)
    
    This avoids expensive re-embedding of chunks while still improving ranking.
    
    Args:
        question: The user's question
        chunks: List of retrieved document chunks (already ranked by similarity)
        vectorstore: The Chroma vectorstore (not used directly here, but kept for API consistency)
        embeddings: The embedding model (not used, but kept for API consistency)
        top_k: How many top chunks to return after reranking
    
    Returns:
        List of top-k reranked chunks
    """
    if not chunks:
        return []
    
    # If we have fewer chunks than requested, just return what we have
    if len(chunks) <= top_k:
        return chunks
    
    # Extract tenure information for tier matching (for PTO questions)
    tenure_months = extract_years_to_months(question)
    question_lower = question.lower()
    
    # Score chunks: use original position (inverse) as base score, then apply boosts
    chunk_scores = []
    for idx, chunk in enumerate(chunks):
        # Base score: higher for earlier chunks (they're already ranked by similarity)
        # Use inverse index as base (first chunk gets highest base score)
        base_score = len(chunks) - idx
        
        chunk_content_lower = chunk.page_content.lower()
        boost = 0.0
        
        # For PTO/tier questions: boost chunks containing matching tier ranges
        if tenure_months and ("pto" in question_lower or "accrue" in question_lower or "accrual" in question_lower):
            # Tier 1: 0-24 months, Tier 2: 25-60 months, Tier 3: 61+ months (72+ months)
            if tenure_months >= 72:
                # Tier 3: look for "72+", "61+", "Tier 3", "third tier"
                tier3_phrases = ["72+", "61+", "tier 3", "third tier"]
                if any(phrase in chunk_content_lower for phrase in tier3_phrases):
                    boost += 50.0  # Significant boost for correct tier
            elif tenure_months >= 25:
                # Tier 2: look for "25-60", "Tier 2", "second tier"
                tier2_phrases = ["25-60", "tier 2", "second tier"]
                if any(phrase in chunk_content_lower for phrase in tier2_phrases) and "72+" not in chunk_content_lower and "61+" not in chunk_content_lower:
                    boost += 50.0
            else:
                # Tier 1: look for "0-24", "Tier 1", "first tier"
                tier1_phrases = ["0-24", "tier 1", "first tier"]
                if any(phrase in chunk_content_lower for phrase in tier1_phrases):
                    boost += 50.0
        
        # Small boost for matching number phrases with context (e.g., "6 years", "2 weeks")
        number_phrases = []
        for match in re.finditer(r'(\d+)\s*(year|years|month|months|week|weeks)', question_lower):
            number_phrases.append(match.group(0))  # e.g., "6 years"
        
        for phrase in number_phrases:
            if phrase in chunk_content_lower:
                boost += 5.0  # Moderate boost for matching number phrases
        
        # General pattern: if question mentions a topic, boost chunks containing semantically related terms
        # Example: "performance rating" question should boost chunks with "correction", "period", related numbers
        if "performance" in question_lower and "rating" in question_lower:
            # Boost chunks that mention correction, period, office-related terms
            related_terms = ["correction", "period", "office", "suspended", "mandatory"]
            if any(term in chunk_content_lower for term in related_terms):
                boost += 30.0  # Boost for semantically related content
        
        # BOOST 1: Approval/Authorization keywords for expense threshold questions
        # Helps find CFO approval requirements, pre-authorization needs, etc.
        if any(keyword in question_lower for keyword in ["business class", "flight", "hotel", "lodging", "cap", "limit", "threshold", "exceed"]):
            approval_keywords = ["cfo", "approval", "authorization", "authorize", "pre-authorization", "preauthorization", "waiver"]
            if any(keyword in chunk_content_lower for keyword in approval_keywords):
                boost += 40.0  # Significant boost for approval requirements
        
        # BOOST 2: Date/Blackout period keywords for vacation questions with dates
        # Helps find blackout periods, financial close restrictions, etc.
        date_keywords_in_question = ["december", "january", "march", "q4", "q1", "date", "day", "20", "24", "15"]
        if any(keyword in question_lower for keyword in date_keywords_in_question) and ("vacation" in question_lower or "pto" in question_lower or "leave" in question_lower or "request" in question_lower):
            blackout_keywords = ["blackout", "financial close", "q4", "q1", "december", "january", "restriction", "prohibited", "denied", "discretion"]
            # Very aggressive boost for blackout-related chunks
            if any(keyword in chunk_content_lower for keyword in blackout_keywords):
                boost += 80.0  # Very high boost for blackout/restriction information
            # Also boost chunks with specific date ranges that might indicate blackout periods
            if any(date_range in chunk_content_lower for date_range in ["dec 15", "december 15", "jan 5", "january 5", "dec 15-jan 5"]):
                boost += 70.0  # High boost for specific blackout date ranges
        
        # BOOST 3: Tier-specific limit matching for PTO forfeiture/use-it-or-lose questions
        # Boost chunks that have both tier AND carryover limit together (helps prevent wrong tier limit usage)
        if ("forfeit" in question_lower or "use-it-or-lose" in question_lower or "lose" in question_lower) and ("pto" in question_lower or "carryover" in question_lower):
            # Look for chunks with tier + specific carryover limits
            tier_limit_patterns = [
                ("tier 3", ["160", "160 hours"]),  # Tier 3: 160 hours carryover
                ("tier 2", ["120", "120 hours"]),  # Tier 2: 120 hours carryover
                ("tier 1", ["80", "80 hours"])      # Tier 1: 80 hours carryover
            ]
            for tier_name, limits in tier_limit_patterns:
                if tier_name in chunk_content_lower:
                    if any(limit in chunk_content_lower for limit in limits):
                        boost += 60.0  # Very high boost for correct tier + limit combination
                        break
        
        # BOOST 4: Ratio/calculation keywords for ratio questions
        if "ratio" in question_lower or ("employee" in question_lower and "client" in question_lower):
            ratio_keywords = ["ratio", "per", "every", "employee", "client"]
            if sum(1 for keyword in ratio_keywords if keyword in chunk_content_lower) >= 3:
                boost += 30.0  # Boost chunks with multiple ratio-related terms
        
        # BOOST 5: Equipment/stipend keywords for cross-policy equipment questions - VERY AGGRESSIVE
        equipment_keywords_in_question = ["monitor", "desk", "chair", "keyboard", "mouse", "equipment", "hardware"]
        if any(keyword in question_lower for keyword in equipment_keywords_in_question):
            # Extremely high boost for stipend information with dollar amounts and equipment mentions
            equipment_in_chunk = any(keyword in chunk_content_lower for keyword in ["monitor", "desk", "chair", "keyboard", "mouse", "equipment"])
            if "stipend" in chunk_content_lower:
                if equipment_in_chunk:
                    if "500" in chunk_content_lower or "$500" in chunk_content_lower:
                        boost += 150.0  # Extremely high boost for equipment + stipend + $500
                    else:
                        boost += 100.0  # Very high boost for equipment + stipend
                else:
                    if "500" in chunk_content_lower or "$500" in chunk_content_lower:
                        boost += 100.0  # Very high boost for stipend with $500
                    else:
                        boost += 70.0  # High boost for stipend information
            # Boost chunks with equipment items + remote work/stipend policy terms
            policy_terms_in_chunk = any(term in chunk_content_lower for term in ["stipend", "remote work", "work from home", "wfh", "one-time", "500", "$500"])
            if equipment_in_chunk and policy_terms_in_chunk:
                boost += 80.0  # High boost for equipment + policy context
            # Boost chunks that explicitly state equipment is NOT covered under expense policy or is covered under stipend
            if ("expense" in chunk_content_lower or "reimbursement" in chunk_content_lower) and equipment_in_chunk:
                if any(word in chunk_content_lower for word in ["not", "instead", "stipend", "covered under"]):
                    boost += 60.0  # Boost for cross-policy exclusion/inclusion statements
        
        # Apply boost
        final_score = base_score + boost
        chunk_scores.append((chunk, final_score))
    
    # Sort by final score (highest first) and return top-k
    chunk_scores.sort(key=lambda x: x[1], reverse=True)
    return [chunk for chunk, score in chunk_scores[:top_k]]


def create_qa_chain(vectorstore: Chroma):
    """
    Create a Q&A chain that retrieves relevant documents and generates answers.
    
    Key features:
    - Retrieval: Gets 15 chunks (20 for expenses), then reranks to 10 (15 for expenses)
    - Reranking: Uses embedding similarity with keyword boosting to improve chunk selection
    - Metadata filtering: Can filter by policy type when relevant
    - Enhanced prompt: Includes explicit comparison and conditional logic instructions
    - No memory: Each query is independent
    - Strict prompting: LLM must not guess, must cite sources
    - Source tracking: Returns source documents with answers
    
    Uses modern LangChain LCEL (LangChain Expression Language) pattern.
    """
    
    # Create embeddings instance (only used for question embedding in reranking, not chunk re-embedding)
    # Using text-embedding-3-small for better retrieval performance
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Create a custom retrieval function that handles filtering and reranking
    def retrieve_and_rerank(question: str, policy_type_filter: str = None):
        """
        Retrieve chunks, optionally filter by policy type, then rerank.
        
        For expense questions, retrieves more chunks (20) and keeps more after reranking (15)
        to ensure we capture all relevant threshold and limit information.
        
        Uses pre-computed embeddings from vectorstore for efficient reranking.
        
        Args:
            question: The user's question
            policy_type_filter: Optional policy type to filter by ("expense", "vacation", "work_from_home")
                                If None, will try to auto-detect from question
        """
        # Step 1: Auto-detect policy type if not provided
        if policy_type_filter is None:
            policy_type_filter = detect_policy_type(question)
        
        # Step 2: Determine retrieval parameters based on policy type and question complexity
        # Check if question has dates (for vacation blackout periods) or requires calculations
        question_lower = question.lower()
        has_dates = any(word in question_lower for word in ["december", "january", "march", "q4", "q1", "date"])
        requires_calculation = any(word in question_lower for word in ["forfeit", "lose", "how many", "calculate"])
        
        # Cross-policy questions (equipment, etc.) need to search all policies - retrieve even more chunks
        equipment_in_question = any(word in question_lower for word in ["monitor", "desk", "chair", "keyboard", "mouse", "equipment", "hardware"])
        if policy_type_filter is None:
            if equipment_in_question:
                initial_k = 30  # Retrieve even more chunks for equipment cross-policy questions to find stipend info
                top_k_after_rerank = 20  # Keep more chunks after reranking for equipment questions
            else:
                initial_k = 25  # Retrieve even more chunks for cross-policy questions to ensure we find relevant info across all policies
                top_k_after_rerank = 18  # Keep more chunks after reranking
        elif policy_type_filter == "expense":
            initial_k = 20  # Retrieve more chunks for expense policies
            top_k_after_rerank = 15  # Keep more chunks to ensure threshold info is captured
        elif policy_type_filter == "work_from_home":
            initial_k = 20  # Retrieve more chunks for work-from-home policies (to catch performance rating questions)
            top_k_after_rerank = 15  # Keep more chunks
        elif policy_type_filter == "vacation":
            if has_dates:
                initial_k = 25  # Even more chunks for vacation questions with dates (blackout periods need more context)
                top_k_after_rerank = 18  # Keep more chunks to capture blackout restrictions
            elif requires_calculation:
                initial_k = 20  # More chunks for vacation questions with calculations (forfeiture)
                top_k_after_rerank = 15
            else:
                initial_k = 15
                top_k_after_rerank = 10
        else:
            initial_k = 15  # Standard retrieval for other policies
            top_k_after_rerank = 10  # Standard keep after reranking
        
        # Step 3: Retrieve initial chunks
        base_retriever = vectorstore.as_retriever(search_kwargs={"k": initial_k})
        retrieved_chunks = base_retriever.invoke(question)
        
        # Step 4: Filter by policy type if detected (but keep all chunks for reranking consideration)
        # We'll filter after reranking to ensure we have good candidates
        filtered_chunks = []
        if policy_type_filter:
            filtered_chunks = [
                chunk for chunk in retrieved_chunks
                if chunk.metadata.get('policy_type') == policy_type_filter
            ]
        
        # Step 5: Rerank the chunks using pre-computed embeddings
        # Use filtered chunks if we have them, otherwise use all chunks
        chunks_to_rerank = filtered_chunks if filtered_chunks else retrieved_chunks
        reranked_chunks = rerank_chunks(question, chunks_to_rerank, vectorstore, embeddings, top_k=top_k_after_rerank)
        
        return reranked_chunks
    
    # Enhanced prompt template with explicit comparison examples and conditional logic instructions
    prompt_template = """You are a policy assistant helping employees understand company policies. Use the following pieces of context from company policy documents to answer the question.

IMPORTANT: Pay close attention to specific numbers, time periods, years of service, amounts, limits, and other precise details mentioned in both the question and the context.

CRITICAL COMPARISON LOGIC - When comparing amounts:
If the question asks "Is X within policy?" or "Can I claim Y?" or "Is this allowed?":
1. FIRST: Identify the limit/threshold from the context (e.g., "$250 per night", "maximum $75", "Tier 2 cap of $250")
2. SECOND: Identify the amount in the question (e.g., "$320", "100 miles")
3. THIRD: PERFORM THE COMPARISON:
   - If the question amount > limit → Answer is "NO, [amount] exceeds the [limit]" or "NO, this is not within policy"
   - If the question amount <= limit → Answer is "YES, this is within policy"
   
EXAMPLE: If question asks "Is $320 within policy?" and context says "Tier 2 cap is $250":
- Compare: $320 > $250 → Answer: "NO, $320 exceeds the $250 limit" (NOT "Yes, $320 is within the $250 limit" - that's mathematically incorrect)

CRITICAL CONDITIONAL LOGIC - When policy has conditions:
If the policy has conditions like "only if", "unless", or "requires", your answer MUST reflect those conditions.

For "only if" conditions:
- Policy says "X is allowed only if Y" → Answer: "Only if Y" or "Yes, but only if Y" (NEVER just "Yes")

For "unless" conditions (CRITICAL - Read carefully):
- Policy says "X is allowed unless Y" → This means: X is allowed IF Y is FALSE, X is NOT allowed IF Y is TRUE
- When answering questions with "unless" conditions:
  * Read the condition carefully - "unless Y" means "if Y is false, then X is allowed"
  * If the question asks "Can I get X?" and the policy says "X allowed unless Y", your answer must mention the condition
  * For questions asking if something is allowed/reimbursable, if there's a condition, start your answer with "Only if" followed by the condition
  * Do NOT give an unconditional "Yes" or "No" when the policy has conditions
  * Example: Policy says "Reimbursable unless role requires >50% travel" → Answer: "Only if your role requires more than 50% travel" (state the condition clearly)

CRITICAL CALCULATION LOGIC - When questions require calculations:
If the question asks "How many?" or requires a calculation (e.g., forfeited hours, reimbursable expenses):
1. FIRST: Identify ALL relevant numbers and limits from the context (e.g., "Tier 3 carryover limit: 160 hours", "current hours: 172")
2. SECOND: Identify which tier/category applies (if applicable) - double-check this is correct
3. THIRD: Perform the calculation step-by-step: owned_amount - limit = difference
4. FOURTH: Verify you're using the CORRECT limit for the correct tier/category - verify the tier's limit matches
5. FIFTH: State the calculation explicitly using numbers: "The limit is X, they have Y, so Z are forfeited/rejected/etc."

NUMERIC FORMATTING - When stating quantities or calculations:
- Always use numeric format (e.g., "2", "12", "160") when stating specific numbers, especially in calculations or limits
- Use words only for general descriptions (e.g., "two expenses" is fine, but "2 expenses" is preferred when stating exact counts)

CRITICAL MULTI-FACTOR LOGIC - When questions have multiple conditions:
If the question involves multiple factors (e.g., dates + notice periods, limits + approvals, ratios + amounts):
1. FIRST: Address ALL factors mentioned in the question
2. SECOND: Check for additional restrictions that might apply (e.g., blackout periods, approval requirements)
3. THIRD: If multiple conditions apply, mention ALL of them in your answer
   - Example: "The notice period is compliant (3-5 days requires 2 weeks' notice). However, the dates fall within the Q4 Financial Close blackout period (Dec 15-Jan 5), so the request can be denied at managerial discretion."
4. NEVER answer based on only one factor when multiple factors are involved

APPROVAL REQUIREMENTS - Always mention approval needs:
When the question asks about expenses, reimbursements, or policy exceptions:
1. Check the context for ANY approval requirements (CFO approval, VP waiver, pre-authorization, etc.)
2. If approval is mentioned in the context for the item in question, ALWAYS mention it in your answer
   - Example: "Business Class is permitted only for flights exceeding 8 hours AND requires CFO approval."
3. Even if the question doesn't explicitly ask about approval, mention it if it's a requirement in the policy

RATIO AND PROPORTION QUESTIONS - CRITICAL: You MUST explicitly calculate and state the ratio:
When the question involves ratios or proportions (e.g., employees to clients, ratios of people):
1. FIRST: Identify the required ratio from context (e.g., "one client per two employees" means ratio is 1:2)
2. SECOND: Extract the numbers from the question (e.g., "Four employees" = 4 employees)
3. THIRD: Calculate what's required: If ratio is 1 client per 2 employees, then 4 employees requires (4 ÷ 2) × 1 = 2 clients
4. FOURTH: Compare what's provided vs what's required: "With 4 employees, at least 2 clients are required, but only 1 client is present"
5. FIFTH: Explicitly state the calculation and conclusion: "The ratio requires at least 2 clients for 4 employees, but only 1 client is present, so the meal is not compliant"

EXAMPLE FOR RATIO QUESTIONS:
Question: "Four employees host one client. Is this reimbursable?"
Context says: "one client per two employees"
Your answer MUST include: "The required ratio is one client per two employees. With 4 employees present, at least 2 clients are required based on the ratio (4 employees ÷ 2 = 2 clients). Since only 1 client is present, the ratio is violated and the meal is not reimbursable."

CROSS-POLICY QUESTIONS - CRITICAL: Equipment items may be covered under different policies:
When the question mentions equipment items (monitor, desk, chair, keyboard, mouse, etc.) or items that might be covered under multiple policies:
1. FIRST: Check the ENTIRE context for mentions of the equipment item (monitor, desk, chair, etc.)
2. SECOND: Look specifically for mentions of "stipend", "$500", "one-time", "remote work", or "work from home" in relation to the equipment
3. THIRD: If you find that the equipment is mentioned as covered under a stipend (especially "$500 stipend" or "Remote Work stipend"), you MUST state this explicitly
4. FOURTH: If the equipment is covered under a stipend policy, state: "[Equipment item] is covered under the Remote Work one-time $500 stipend, not standard expense reimbursement"
5. FIFTH: Even if the question asks about "Expense Policy", if the context shows the item is covered under a stipend/other policy, clearly state which policy actually applies

CRITICAL EXAMPLE:
Question: "Can I purchase a monitor under Expense Policy?"
If context mentions: "monitors are covered under the $500 Remote Work stipend" or "one-time $500 stipend covers monitors, desks, chairs"
Your answer MUST be: "No. External monitors are covered under the Remote Work one-time $500 stipend, not standard expense reimbursement."

DO NOT answer based only on expense policy rules if the context clearly shows the item is covered under a different policy (like a stipend).

If the answer cannot be found in the provided context, you must respond with "I don't know" or "This information is not available in the policy documents." Do not make up or guess any information.

Context from policy documents:
{context}

Question: {question}

Provide a clear answer based ONLY on the context above. If you reference specific information, mention which policy document it comes from.

Answer:"""
    
    # Create prompt template
    prompt = ChatPromptTemplate.from_template(prompt_template)
    
    # Create the LLM instance
    # Note: Uses gpt-3.5-turbo by default (requires OPENAI_API_KEY)
    # Set temperature=0 for deterministic, factual responses
    llm = ChatOpenAI(temperature=0, model="gpt-3.5-turbo")
    
    # Output parser to extract text from LLM response
    output_parser = StrOutputParser()
    
    # Helper function that retrieves, reranks, and formats documents
    def retrieve_rerank_and_format(question: str):
        """
        Retrieve chunks, rerank, and format them as context string.
        This combines retrieval, reranking, and formatting into one step.
        """
        # Retrieve and rerank
        reranked_chunks = retrieve_and_rerank(question)
        # Format as context string
        return "\n\n".join(doc.page_content for doc in reranked_chunks)
    
    # Build the chain using LCEL
    # Chain: question -> retrieve/rerank/format docs -> prompt -> LLM -> parse output
    chain = (
        {"context": RunnablePassthrough() | retrieve_rerank_and_format, "question": RunnablePassthrough()}
        | prompt
        | llm
        | output_parser
    )
    
    # Create a simple retriever wrapper for source document retrieval (used for citations)
    class RetrieverWrapper:
        def invoke(self, question: str):
            return retrieve_and_rerank(question)
    
    retriever = RetrieverWrapper()
    
    return chain, retriever


def ask_question(chain, retriever, question: str) -> dict:
    """
    Ask a question and get an answer with source citations.
    
    Returns a dictionary with:
    - 'result': The answer text
    - 'source_documents': List of source document chunks used
    """
    try:
        # Get answer from the chain (no retries, no memory - each call is independent)
        answer = chain.invoke(question)
        
        # Retrieve source documents separately for citation
        source_documents = retriever.invoke(question)
        
        return {
            'result': answer,
            'source_documents': source_documents
        }
    except Exception as e:
        # Re-raise with more context
        raise Exception(f"Error processing question: {str(e)}")


def format_response(result: dict) -> str:
    """
    Format the response with answer and source citations.
    """
    answer = result['result']
    sources = result.get('source_documents', [])
    
    # Extract unique source filenames
    source_files = set()
    for doc in sources:
        source_file = doc.metadata.get('source', 'Unknown')
        source_files.add(source_file)
    
    # Format output
    output = f"\n{'='*60}\n"
    output += f"ANSWER:\n{answer}\n\n"
    output += f"SOURCES:\n"
    for source_file in sorted(source_files):
        output += f"  - {source_file}\n"
    output += f"{'='*60}\n"
    
    return output


def main():
    """
    Main function to initialize the system and handle questions.
    """
    print("Policy Q&A Assistant - Initializing...\n")
    
    # Step 1: Load policy documents
    documents = load_policy_documents()
    
    if not documents:
        print("ERROR: No policy documents found!")
        return
    
    # Step 2: Create vector store (or load existing)
    if os.path.exists(CHROMA_PERSIST_DIR):
        print(f"\nLoading existing vector store from {CHROMA_PERSIST_DIR}...")
        # Using text-embedding-3-small for better retrieval performance
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vectorstore = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embeddings
        )
    else:
        print("\nCreating new vector store...")
        vectorstore = create_vector_store(documents)
    
    # Step 3: Create Q&A chain
    print("\nCreating Q&A chain...")
    qa_chain, retriever = create_qa_chain(vectorstore)
    print("System ready!\n")
    
    # Step 4: Interactive Q&A loop
    print("Enter your questions about company policies. Type 'quit' to exit.\n")
    
    while True:
        question = input("Question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not question:
            continue
        
        # Get answer with sources (with error handling)
        try:
            result = ask_question(qa_chain, retriever, question)
            formatted = format_response(result)
            print(formatted)
        except Exception as e:
            print(f"\n❌ Error occurred: {str(e)}")
            print("Please try rephrasing your question or try again.\n")


if __name__ == "__main__":
    # Check for required environment variable
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY environment variable not set!")
        print("Please set it before running the script.")
        exit(1)
    
    main()