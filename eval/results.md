# Policy Lens benchmark

Embedding `fastembed:BAAI/bge-small-en-v1.5` · Reranker `FlashRank TinyBERT`

Each mode runs on all questions. Hit Rate, Recall, and MRR are macro-averaged over answerable questions. Pages are one-based PDF file positions. A match requires the page, the indexed clause when annotated, and the evidence text anchor. Printed clause labels can be more specific than indexed clauses. Recall counts distinct labeled targets. Latency includes all questions after model warm-up and excludes indexing and report generation.

## Retrieval comparison

| Mode | Scored / run | Hit Rate@5 | Recall@5 | MRR@5 | Avg retrieval (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25_only` | 25 / 30 | 76.0% | 67.3% | 0.601 | 2.21 |
| `vector_only` | 25 / 30 | 88.0% | 80.0% | 0.673 | 9.22 |
| `hybrid_rrf` | 25 / 30 | 84.0% | 79.3% | 0.738 | 10.34 |
| `hybrid_rerank` | 25 / 30 | 80.0% | 73.3% | 0.730 | 81.91 |

## By category

### Exact sub-limits and tables

| Mode | Scored / run | Hit Rate@5 | Recall@5 | MRR@5 | Avg retrieval (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25_only` | 7 / 7 | 71.4% | 64.3% | 0.529 | 2.43 |
| `vector_only` | 7 / 7 | 100.0% | 92.9% | 0.786 | 9.64 |
| `hybrid_rrf` | 7 / 7 | 100.0% | 92.9% | 0.707 | 10.71 |
| `hybrid_rerank` | 7 / 7 | 85.7% | 85.7% | 0.750 | 97.07 |

### Exact clauses and waiting periods

| Mode | Scored / run | Hit Rate@5 | Recall@5 | MRR@5 | Avg retrieval (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25_only` | 7 / 7 | 85.7% | 78.6% | 0.786 | 2.06 |
| `vector_only` | 7 / 7 | 85.7% | 71.4% | 0.679 | 9.02 |
| `hybrid_rrf` | 7 / 7 | 85.7% | 85.7% | 0.857 | 10.19 |
| `hybrid_rerank` | 7 / 7 | 85.7% | 78.6% | 0.857 | 73.31 |

### Semantic paraphrases

| Mode | Scored / run | Hit Rate@5 | Recall@5 | MRR@5 | Avg retrieval (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25_only` | 7 / 7 | 57.1% | 57.1% | 0.369 | 2.26 |
| `vector_only` | 7 / 7 | 71.4% | 64.3% | 0.440 | 9.25 |
| `hybrid_rrf` | 7 / 7 | 57.1% | 57.1% | 0.500 | 10.84 |
| `hybrid_rerank` | 7 / 7 | 57.1% | 57.1% | 0.500 | 86.29 |

### Compound queries

| Mode | Scored / run | Hit Rate@5 | Recall@5 | MRR@5 | Avg retrieval (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25_only` | 4 / 4 | 100.0% | 70.8% | 0.812 | 2.22 |
| `vector_only` | 4 / 4 | 100.0% | 100.0% | 0.875 | 9.46 |
| `hybrid_rrf` | 4 / 4 | 100.0% | 83.3% | 1.000 | 9.99 |
| `hybrid_rerank` | 4 / 4 | 100.0% | 70.8% | 0.875 | 76.24 |

### Unanswerable

| Mode | Scored / run | Hit Rate@5 | Recall@5 | MRR@5 | Avg retrieval (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25_only` | 0 / 5 | N/A | N/A | N/A | 2.04 |
| `vector_only` | 0 / 5 | N/A | N/A | N/A | 8.70 |
| `hybrid_rrf` | 0 / 5 | N/A | N/A | N/A | 9.62 |
| `hybrid_rerank` | 0 / 5 | N/A | N/A | N/A | 71.12 |

## End-to-end QA

Generator `gemini-3.5-flash-lite` · `hybrid_rerank` · 30 questions

| Metric | Value |
| --- | ---: |
| Verdict accuracy | 40.0% |
| Citation verification rate | 82.8% |
| Abstention accuracy | 66.7% |
| Unanswerable abstention rate | 100.0% |
| Answerable false abstention rate | 40.0% |
| Dropped hallucinated citations | 5 |
| Avg end-to-end latency (ms) | 3713.89 |
| Estimated cost per 1,000 queries (USD) | $0.947257 |

Citation rate counts verified quotes over all proposed citations. Question verdict and abstention score exact labels. The latency includes retrieval, generation, verification, and retry waits, and excludes configured pacing between questions. Cost uses the generator's configured pricing.

## Automatic failure analysis

Up to six grounded queries ranked by lowest average evidence recall across the four modes, then by reciprocal rank and question ID.

### nm-04 · Exact clauses and waiting periods

Under Excl02, how long must I wait for cataract surgery if it is not due to an accident and there is no longer PED wait? (`new_india_mediclaim.pdf`)

**Expected evidence** · p16 / Excl 02 ("Cataract and age-related eye ailments")
**Expected answer details** · 24 months, Cataract

| Mode | Recall@5 | Retrieved in rank order | First result excerpt | Missing references |
| --- | ---: | --- | --- | --- |
| `bm25_only` | 0.0% | p15 / Excl 02 (text) → p17 / Excl 08 (text) → p4 / 2.27 (text) → p12 / 3.15 (text) → p19 / Excl 18 (text) | 4.2 SPECIFIC WAITING PERIOD (Code- Excl02) a. Expenses related to the treatment of the following listed c… | p16 / Excl 02 ("Cataract and age-related eye ailments") |
| `vector_only` | 0.0% | p15 / Excl 02 (text) → p18 / Excl 15 (text) → p15 / Excl 01 (text) → p18 / Excl 14 (text) → p16 / Excl 02 (text) | 4.2 SPECIFIC WAITING PERIOD (Code- Excl02) a. Expenses related to the treatment of the following listed c… | p16 / Excl 02 ("Cataract and age-related eye ailments") |
| `hybrid_rrf` | 0.0% | p15 / Excl 02 (text) → p17 / Excl 08 (text) → p19 / Excl 18 (text) → p12 / 3.15 (text) → p16 / Excl 03 (text) | 4.2 SPECIFIC WAITING PERIOD (Code- Excl02) a. Expenses related to the treatment of the following listed c… | p16 / Excl 02 ("Cataract and age-related eye ailments") |
| `hybrid_rerank` | 0.0% | p15 / Excl 02 (text) → p16 / Excl 03 (text) → p17 / Excl 08 (text) → p15 / Excl 01 (text) → p19 / Excl 18 (text) | 4.2 SPECIFIC WAITING PERIOD (Code- Excl02) a. Expenses related to the treatment of the following listed c… | p16 / Excl 02 ("Cataract and age-related eye ailments") |

### st-05 · Semantic paraphrases

I needed tests in the weeks leading up to an admission that the insurer accepted. How far back will it consider related expenses? (`star_comprehensive.pdf`)

**Expected evidence** · p11 / II.5 ("exceeding 60 days prior to the date")
**Expected answer details** · 60 days, admissible hospitalization claim

| Mode | Recall@5 | Retrieved in rank order | First result excerpt | Missing references |
| --- | ---: | --- | --- | --- |
| `bm25_only` | 0.0% | p11 / unnumbered (text) → p6 / unnumbered (text) → p5 / unnumbered (text) → p13 / unnumbered (text) → p30 / Excl 01 (text) | organ transplantation from the Donor to respect of ailment for which the the Recipient Insured Person are… | p11 / II.5 ("exceeding 60 days prior to the date") |
| `vector_only` | 0.0% | p42 / unnumbered (text) → p14 / unnumbered (text) → p16 / unnumbered (text) → p42 / unnumbered (text) → p37 / Excl 08 (text) | 13. Possibility of Revision of Terms of the Policyholder has opted for Payment of Policy including the Pr… | p11 / II.5 ("exceeding 60 days prior to the date") |
| `hybrid_rrf` | 0.0% | p16 / unnumbered (text) → p30 / unnumbered (text) → p10 / unnumbered (text) → p41 / unnumbered (text) → p40 / unnumbered (text) | this benefit after continuous coverage under Star Comprehensive Insurance Policy with the Company, after … | p11 / II.5 ("exceeding 60 days prior to the date") |
| `hybrid_rerank` | 0.0% | p30 / unnumbered (text) → p23 / unnumbered (text) → p6 / unnumbered (text) → p16 / unnumbered (text) → p31 / Excl 01 (text) | 25. Optional Cover (Buy Back of Pre-Existing of the first policy with us. This exclusion Disease Waiting … | p11 / II.5 ("exceeding 60 days prior to the date") |

### hd-05 · Semantic paraphrases

For an eligible procedure that lets me leave the same afternoon, does the insurer still insist I stay overnight? (`hdfc_optima_secure.pdf`)

**Expected evidence** · p11 / 1.1.1 ("24 consecutive hours"); p12 / 1.1.1 ("time limit shall not apply in respect of Day Care Treatment")
**Expected answer details** · 24 consecutive hours, time limit shall not apply, Day Care Treatment

| Mode | Recall@5 | Retrieved in rank order | First result excerpt | Missing references |
| --- | ---: | --- | --- | --- |
| `bm25_only` | 0.0% | p8 / 1.2 (table) → p6 / unnumbered (text) → p4 / 1.1 (text) → p7 / unnumbered (text) → p68 / 1.7 (text) | ¦ Def. 3. Aggregate Deductible refers to a cost-sharing agreement between the Insurer and the Insured. ¦ … | p11 / 1.1.1 ("24 consecutive hours"); p12 / 1.1.1 ("time limit shall not apply in respect of Day Care Treatment") |
| `vector_only` | 50.0% | p16 / 2.2 (text) → p30 / unnumbered (text) → p12 / 1.1.1 (text) → p10 / 1.2 (text) → p24 / 2.11 (text) | Daily Cash for Shared Room The Company shall pay a daily cash amount as specified in Policy Schedule for … | p11 / 1.1.1 ("24 consecutive hours") |
| `hybrid_rrf` | 0.0% | p10 / 1.2 (text) → p30 / 2.17 (text) → p36 / 1.5 (text) → p8 / 1.2 (table) → p16 / 2.2 (text) | Policy Schedule. Def. 24. Preventive Health Check-up means a package of medical test(s) undertaken for ge… | p11 / 1.1.1 ("24 consecutive hours"); p12 / 1.1.1 ("time limit shall not apply in respect of Day Care Treatment") |
| `hybrid_rerank` | 0.0% | p30 / 2.17 (text) → p4 / 1.1 (text) → p2 / unnumbered (text) → p10 / 1.2 (text) → p7 / unnumbered (text) | shall not be provided if the Policy is not Renewed further. iii. The amount specified in the Policy sched… | p11 / 1.1.1 ("24 consecutive hours"); p12 / 1.1.1 ("time limit shall not apply in respect of Day Care Treatment") |

### uh-04 · Semantic paraphrases

Will this plan pay for reshaping healthy teeth just to improve my smile, with no sickness or injury? (`new_india_universal_health.pdf`)

**Expected evidence** · p13 / 4.23 ("cosmetic or aesthetic procedure")
**Expected answer details** · Dental treatment, cosmetic or aesthetic

| Mode | Recall@5 | Retrieved in rank order | First result excerpt | Missing references |
| --- | ---: | --- | --- | --- |
| `bm25_only` | 0.0% | p8 / 3.0 (text) → p16 / unnumbered (text) → p7 / 2.51 (text) → p3 / 2.17 (text) → p17 / 5.10 (text) | In the event of any claim becoming admissible under this scheme, the company will pay through TPA to the … | p13 / 4.23 ("cosmetic or aesthetic procedure") |
| `vector_only` | 100.0% | p13 / 4.23 (text) → p12 / Excl 08 (text) → p2 / 2.11 (text) → p10 / 3.4 (table) → p22 / unnumbered (table) | 4.23 Any Dental treatment or surgery which is a corrective, cosmetic or aesthetic procedure, including we… | — |
| `hybrid_rrf` | 0.0% | p16 / unnumbered (text) → p11 / Excl 05 (text) → p8 / unnumbered (text) → p7 / 3.0 (text) → p18 / 5.19 (text) | MIGRATION: You will have the option to migrate the policy to other Health Insurance products/plans offere… | p13 / 4.23 ("cosmetic or aesthetic procedure") |
| `hybrid_rerank` | 0.0% | p7 / 3.0 (text) → p11 / Excl 05 (text) → p16 / unnumbered (text) → p4 / 2.18 (text) → p22 / unnumbered (table) | 3.0 BENEFITS COVERED UNDER THE POLICY Subject to the terms, conditions, exclusions and definitions contai… | p13 / 4.23 ("cosmetic or aesthetic procedure") |

### nm-02 · Exact sub-limits and tables

If I buy Optional Cover III with an Rs. 8 lakh sum insured, what additional cataract amount does it add and when can I use it? (`new_india_mediclaim.pdf`)

**Expected evidence** · p12 / 3.15 ("Rs. 8,00,000 | Rs. 80,000"); p12 / 3.15 ("thirty-six months from the date of opting this cover")
**Expected answer details** · 80,000, thirty-six months

| Mode | Recall@5 | Retrieved in rank order | First result excerpt | Missing references |
| --- | ---: | --- | --- | --- |
| `bm25_only` | 50.0% | p12 / 3.15 (text) → p12 / 3.17 (text) → p11 / 3.13 (text) → p11 / 3.14 (text) → p12 / 3.15 (table) | 3.15 OPTIONAL COVER III: REVISION IN LIMIT OF CATARACT This optional cover, if opted, will be in addition… | p12 / 3.15 ("thirty-six months from the date of opting this cover") |
| `vector_only` | 50.0% | p12 / 3.15 (text) → p12 / 3.15 (table) → p9 / 3.3 (text) → p11 / 3.13 (text) → p12 / 3.17 (text) | 3.15 OPTIONAL COVER III: REVISION IN LIMIT OF CATARACT This optional cover, if opted, will be in addition… | p12 / 3.15 ("thirty-six months from the date of opting this cover") |
| `hybrid_rrf` | 50.0% | p12 / 3.15 (text) → p12 / 3.15 (table) → p12 / 3.17 (text) → p11 / 3.13 (text) → p11 / 3.14 (text) | 3.15 OPTIONAL COVER III: REVISION IN LIMIT OF CATARACT This optional cover, if opted, will be in addition… | p12 / 3.15 ("thirty-six months from the date of opting this cover") |
| `hybrid_rerank` | 0.0% | p12 / 3.15 (text) → p11 / 3.13 (text) → p12 / 3.17 (text) → p11 / 3.14 (text) → p28 / 5.28 (text) | 3.15 OPTIONAL COVER III: REVISION IN LIMIT OF CATARACT This optional cover, if opted, will be in addition… | p12 / 3.15 ("Rs. 8,00,000 ¦ Rs. 80,000"); p12 / 3.15 ("thirty-six months from the date of opting this cover") |

### nm-07 · Compound queries

What are the daily limits for my ward and critical-care bed, and what is the standard per-eye cataract payout cap before any optional enhancement? (`new_india_mediclaim.pdf`)

**Expected evidence** · p9 / 3.1(a) ("not exceeding 1% of the Sum Insured per day"); p9 / 3.1(b) ("not exceeding 2% of the Sum Insured per day"); p9 / 3.3 ("for each eye, shall not exceed 20% of the Sum Insured")
**Expected answer details** · 1% per day, 2% per day, 20% of the Sum Insured, 50,000 per eye

| Mode | Recall@5 | Retrieved in rank order | First result excerpt | Missing references |
| --- | ---: | --- | --- | --- |
| `bm25_only` | 33.3% | p3 / 2.20 (text) → p26 / 5.24 (text) → p4 / 2.21 (text) → p9 / 3.3 (text) → p12 / 3.15 (text) | 2.20 ICU (INTENSIVE CARE UNIT) means an identified section, ward or wing of a Hospital which is under the… | p9 / 3.1(a) ("not exceeding 1% of the Sum Insured per day"); p9 / 3.1(b) ("not exceeding 2% of the Sum Insured per day") |
| `vector_only` | 100.0% | p12 / 3.15 (table) → p9 / 3.3 (text) → p12 / 3.15 (text) → p9 / 3.1 (table) → p4 / 2.21 (text) | ¦ Sum Insured ¦ Additional Cataract limit ¦ ¦ --- ¦ --- ¦ ¦ Rs. 8,00,000 ¦ Rs. 80,000 ¦ ¦ Rs. 10,00,000 ¦… | — |
| `hybrid_rrf` | 33.3% | p9 / 3.3 (text) → p4 / 2.21 (text) → p12 / 3.15 (text) → p26 / 5.24 (text) → p36 / unnumbered (table) | 3.3 LIMIT ON PAYMENT FOR CATARACT: Our liability for payment of any claim relating to Cataract, for each … | p9 / 3.1(a) ("not exceeding 1% of the Sum Insured per day"); p9 / 3.1(b) ("not exceeding 2% of the Sum Insured per day") |
| `hybrid_rerank` | 33.3% | p12 / 3.15 (text) → p9 / 3.3 (text) → p3 / 2.20 (text) → p4 / 2.21 (text) → p3 / 2.18 (text) | 3.15 OPTIONAL COVER III: REVISION IN LIMIT OF CATARACT This optional cover, if opted, will be in addition… | p9 / 3.1(a) ("not exceeding 1% of the Sum Insured per day"); p9 / 3.1(b) ("not exceeding 2% of the Sum Insured per day") |
