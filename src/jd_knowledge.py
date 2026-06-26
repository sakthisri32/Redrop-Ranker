"""
jd_knowledge.py

Structured, human-reviewed encoding of the job description for:
  "Senior AI Engineer — Founding Team" @ Redrob AI

This is NOT a generic "parse any JD with an LLM" module. The brief explicitly
says the right answer requires reasoning about "the gap between what the JD
says and what the JD means" -- so a human (us) reads the JD once, carefully,
and encodes the *meaning* here as data. The ranker then operates purely over
this structured representation, which is what makes it auditable, fast, and
reproducible without any network/LLM calls at ranking time.

If Redrob swaps in a different JD, this file is what a recruiter/engineer
would edit -- the rest of the pipeline is JD-agnostic.
"""

# ---------------------------------------------------------------------------
# 1. Core requirement keywords, weighted by how central they are to the role.
#    These drive both the skill-trust score and the TF-IDF/LSA semantic
#    similarity target document (see semantic.py).
# ---------------------------------------------------------------------------

# "Things you absolutely need" -- production experience, not just familiarity.
MUST_HAVE_SKILLS = {
    # embeddings / retrieval
    "Embeddings": 1.0, "Sentence Transformers": 1.0, "Vector Search": 1.0,
    "Semantic Search": 1.0, "Information Retrieval": 1.0, "RAG": 0.9,
    "FAISS": 0.9, "Pinecone": 0.9, "Weaviate": 0.9, "Milvus": 0.9,
    "Qdrant": 0.9, "Elasticsearch": 0.9, "OpenSearch": 0.9, "pgvector": 0.8,
    "BM25": 0.9, "Learning to Rank": 1.0, "Hugging Face Transformers": 0.7,
    # python / eval
    "Python": 1.0, "NLP": 0.8, "Machine Learning": 0.7, "Deep Learning": 0.6,
    "scikit-learn": 0.6, "PyTorch": 0.6, "TensorFlow": 0.5,
    # plain-language paraphrase forms seen in the dataset (Tier-5 candidates)
    "Information Retrieval Systems": 1.0, "Search Backend": 1.0,
    "Text Encoders": 0.9, "Vector Representations": 1.0,
    "Content Matching": 0.8, "Model Adaptation": 0.6,
    "Ranking Systems": 1.0, "Search & Discovery": 0.9,
    "Search Infrastructure": 1.0, "Indexing Algorithms": 0.9,
}

# "Would like but won't reject for" -- nice-to-have, smaller weight, never
# load-bearing on their own.
NICE_TO_HAVE_SKILLS = {
    "LoRA": 0.5, "QLoRA": 0.5, "PEFT": 0.5, "Fine-tuning LLMs": 0.5,
    "MLOps": 0.4, "MLflow": 0.3, "Weights & Biases": 0.3, "Kubeflow": 0.3,
    "LangChain": 0.3, "LlamaIndex": 0.3, "Haystack": 0.4,
    "Prompt Engineering": 0.3, "Feature Engineering": 0.3,
    "Statistical Modeling": 0.3, "Data Science": 0.2,
}

# Distractor / off-target skill clusters. High presence of these *without*
# any must-have skills is the keyword-stuffer trap signature (CV, speech,
# generic web/infra skills dressed up as "AI" via co-occurring buzzwords).
OFF_TARGET_SKILL_HINT = {
    "Image Classification", "Computer Vision", "OpenCV", "YOLO", "CNN",
    "GANs", "Diffusion Models", "Object Detection", "Speech Recognition",
    "ASR", "TTS", "Time Series", "Forecasting", "Reinforcement Learning",
}

# ---------------------------------------------------------------------------
# 2. Title tiers. The dataset's current_title field is a strong, low-noise
#    signal (unlike skills, which are near-random). We bucket titles into
#    explicit relevance tiers based on a close reading of the JD's
#    "how to read between the lines" section.
# ---------------------------------------------------------------------------

# Tier 5: exact-role match. The ideal title.
TITLE_TIER_5 = {
    "AI Engineer", "Senior AI Engineer", "Lead AI Engineer",
    "Machine Learning Engineer", "Applied ML Engineer",
    "Recommendation Systems Engineer", "Search Engineer",
    "Staff Machine Learning Engineer", "Senior Machine Learning Engineer",
    "Senior Applied Scientist", "Applied Scientist",
}

# Tier 4: strongly adjacent -- core ML/AI IC roles, slightly different framing.
TITLE_TIER_4 = {
    "Senior Software Engineer (ML)", "ML Engineer", "AI Specialist",
    "AI Research Engineer", "Senior Data Scientist", "Data Scientist",
    "Computer Vision Engineer",  # adjacent but JD explicitly downweights CV-only
    "Junior ML Engineer",
}

# Tier 3: data/ML-adjacent infra roles -- plausible feeder profiles,
# especially the "data-infra-to-ML transitioner" archetype the dataset
# clearly encodes (see candidate CAND_0000001-style summaries).
TITLE_TIER_3 = {
    "Senior Data Engineer", "Data Engineer", "Data Analyst",
    "Analytics Engineer", "Senior Software Engineer", "Software Engineer",
    "Backend Engineer",
}

# Tier 2: generic software/infra roles -- only relevant via strong skill/
# semantic evidence, not by title alone.
TITLE_TIER_2 = {
    "Cloud Engineer", "DevOps Engineer", "Full Stack Developer",
    "Java Developer", ".NET Developer", "Frontend Engineer",
    "Mobile Developer", "QA Engineer",
}

# Tier 1 / 0: explicitly off-target by function. These titles get a hard
# ceiling regardless of skill keyword overlap -- this is the direct
# countermeasure to the "Marketing Manager with all the AI keywords"
# trap the JD calls out by name.
TITLE_OFF_TARGET = {
    "Business Analyst", "HR Manager", "Mechanical Engineer", "Accountant",
    "Project Manager", "Customer Support", "Operations Manager",
    "Content Writer", "Sales Executive", "Civil Engineer",
    "Graphic Designer", "Marketing Manager",
}

TITLE_TIER_SCORE = {}
for t in TITLE_TIER_5:
    TITLE_TIER_SCORE[t] = 5
for t in TITLE_TIER_4:
    TITLE_TIER_SCORE[t] = 4
for t in TITLE_TIER_3:
    TITLE_TIER_SCORE[t] = 3
for t in TITLE_TIER_2:
    TITLE_TIER_SCORE[t] = 2
for t in TITLE_OFF_TARGET:
    TITLE_TIER_SCORE[t] = 0

# ---------------------------------------------------------------------------
# 3. Company-type classification. JD explicitly penalizes consulting-only
#    careers and rewards product-company experience, with extra credit for
#    AI-native / high-relevance employers.
# ---------------------------------------------------------------------------

CONSULTING_FIRMS = {
    "TCS", "Infosys", "Wipro", "Accenture", "Cognizant", "Capgemini",
    "HCL", "Tech Mahindra", "Mindtree", "Mphasis",
}

# Employers where the work itself is very likely to be ML/IR/ranking-relevant
# (AI-native companies, or companies with well-known large-scale recsys/
# search problems). Used as a small positive prior, never load-bearing.
HIGH_RELEVANCE_EMPLOYERS = {
    "Sarvam AI", "Krutrim", "Mad Street Den", "Observe.AI", "Haptik",
    "Yellow.ai", "Rephrase.ai", "Saarthi.ai", "Wysa", "Verloop.io",
    "Niramai", "Genpact AI", "Google", "Meta", "Microsoft", "Amazon",
    "Netflix", "LinkedIn", "Salesforce", "Apple", "Adobe",
    "Flipkart", "Swiggy", "Zomato", "Razorpay", "PhonePe", "Paytm",
    "Ola", "Meesho", "CRED", "Glance",
}

# ---------------------------------------------------------------------------
# 4. Pure-research-lab style employers (none observed directly in this
#    closed company universe, but kept as an explicit, documented empty
#    guard so the disqualifier logic in scoring.py has a defined hook
#    if the company list changes in a future JD/dataset revision).
# ---------------------------------------------------------------------------
PURE_RESEARCH_EMPLOYERS: set[str] = set()

# ---------------------------------------------------------------------------
# 5. Location preferences (JD section "On location, comp, and logistics")
# ---------------------------------------------------------------------------
PREFERRED_CITIES = {"Pune", "Noida"}
WELCOME_CITIES = {"Hyderabad", "Pune", "Mumbai", "Delhi", "Noida", "Gurgaon"}
# Treated as part of "Delhi NCR" per JD
NCR_CITIES = {"Delhi", "Noida", "Gurgaon", "Gurugram", "Faridabad", "Ghaziabad"}

# ---------------------------------------------------------------------------
# 6. Experience band. JD gives 5-9 yrs as the advertised range but says
#    explicitly it's a soft band ("we'll seriously consider candidates
#    outside the band if other signals are strong") -- so we use a smooth
#    falloff, not a hard cutoff.
# ---------------------------------------------------------------------------
EXPERIENCE_BAND_MIN = 5.0
EXPERIENCE_BAND_MAX = 9.0
EXPERIENCE_SOFT_MIN = 3.0   # below this, steep penalty
EXPERIENCE_SOFT_MAX = 13.0  # above this, steep penalty (over-qualified / title-chaser risk)

# ---------------------------------------------------------------------------
# 7. Free-text target document for semantic similarity (TF-IDF/LSA). This is
#    a distilled version of the "ideal candidate" paragraph from the JD,
#    used as the query vector that candidate summaries/career text are
#    compared against. Deliberately written in BOTH buzzword and plain-
#    language registers so it doesn't itself become a keyword-matching trap.
# ---------------------------------------------------------------------------
JD_SEMANTIC_TARGET = """
Senior AI engineer who owns the intelligence layer of a product: ranking,
retrieval, and matching systems that decide what users see. Production
experience with embeddings-based retrieval, vector databases, hybrid search,
semantic search, and information retrieval at scale. Has built or rebuilt a
search, ranking, or recommendation system end to end -- from how content is
represented internally through to how relevant results are surfaced for user
intent. Comfortable across the full stack of the middle layer: infrastructure,
algorithms, and product judgment together. Deep experience designing offline
evaluation frameworks for ranking quality -- NDCG, MRR, MAP -- and connecting
offline metrics to online A/B test outcomes; understands that most retrieval
problems are evaluation problems in disguise. Strong Python engineering,
production code quality, not just notebooks. Comfortable shipping a working
v1 quickly rather than waiting for a perfect system, while still caring about
long-term architecture. Has worked at a product company, not only as an
external services/consulting vendor. Prior exposure to recommendation
systems, search infrastructure, indexing, text encoders, content matching,
and ranking algorithms, described either in modern ML vocabulary or in plain
engineering language. Writes a lot, communicates clearly, and can defend
technical decisions with reference to real systems shipped to real users.
"""
