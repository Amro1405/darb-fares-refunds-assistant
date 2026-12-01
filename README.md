# Darb Fares and Refunds Assistant

An AI-powered customer service assistant for Darb Transit using RAG, LLMs, and Function Calling.
Developed as part of the SDAIA Academy AE-203 Capstone Project.

The assistant answers rider questions about fares, fare caps, concessions and refunds in Arabic or English,
checks trip status, decides refund eligibility for delays and cancellations, and prepares complaint tickets.
**Refund eligibility is always decided by Python code from the trip status and policies P03/P04, never by the language model.**

[Open the notebook in Google Colab](https://colab.research.google.com/github/Amro1405/darb-fares-refunds-assistant/blob/main/Darb_Fares_Refunds_Capstone.ipynb)

---

## Workflow

```mermaid
flowchart TD
    Q[Rider question<br/>Arabic or English] --> S[safe_question<br/>mask personal data, block prompt injection]
    S --> A{Darb agent<br/>LangChain create_agent}
    A -->|general policy question| P[search_policies]
    P --> R[RAG: ChromaDB + multilingual embeddings<br/>policies P01-P05, P12, P13]
    R --> C[Answer with citations e.g. P03.1<br/>checked by Python]
    A -->|route / date / refund / complaint| T[process_trip_request]
    T --> E[Extract complaint fields<br/>Pydantic structured output]
    E --> G[get_trip_status<br/>official darb.TripStatus]
    G --> F[check_refund_eligibility<br/>Python rules P03 / P04]
    F --> K{Ticket requested?}
    K -->|yes, after confirmation| N[create_ticket<br/>official darb.Tickets]
    K -->|no| O
    N --> O[Grounded answer in the rider's language]
    C --> O
```

- **RAG:** only in-force policies P01–P05, P12 and P13 are indexed, one chunk per policy section, so every citation points to an exact section. The superseded policy P31 is excluded, and sections that look like planted instructions are filtered out before indexing.
- **Citation check:** an answer is accepted only if it cites at least one section ID and every cited ID was actually retrieved. Otherwise the assistant abstains.
- **Structured output:** complaint fields (`intent`, `category`, `route`, `date`, `refund_requested`, `ticket_requested`, `announced_24h`, `next_trip_minutes`) are extracted into a Pydantic `Complaint` schema. The schema has no eligibility field, so the model cannot decide it.
- **Refund rules (Python):** metro delay ≥ 15 min, bus delay ≥ 25 min, claim within 14 days, no refund for delays announced ≥ 24 h ahead (P03). A cancellation is refunded when the next trip leaves more than 30 min later (P04). Missing information returns `None` (undecided) instead of a guess.
- **Tools:** `get_trip_status` and `create_ticket` wrap the official `darb.TripStatus().get()` and `darb.Tickets().create()` services. No new backend was built. Tool errors are returned as messages, not crashes.
- **Ticket safety:** the agent has no ticket-creation tool. A ticket is created only when the caller passes `confirm_ticket=True`, after the rider reviews the answer.

## Technologies

| Area | Tools |
|---|---|
| Environment | Python, Google Colab |
| LLM | Groq API, model `openai/gpt-oss-20b`, `temperature=0` |
| Orchestration | LangChain (`ChatGroq`, prompts, chains, `@tool`, `create_agent`) |
| Retrieval | ChromaDB, Hugging Face embeddings `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Structured output | Pydantic + `with_structured_output(method="function_calling")` |
| Data and services | Official AE-203 files: `labs/darb.py`, `labs/data/` (policies, `network.json`) |
| Interface | Gradio chat (optional) |

## Setup and run

1. Open the notebook in Google Colab using the link above.
2. Add your Groq key in **Colab Secrets** (🔑 icon) with the name `GROQ_API_KEY` and enable notebook access.
   The key is read with `userdata.get("GROQ_API_KEY")`. No key is stored in this repository.
3. Run **Runtime → Run all**. The notebook installs the libraries and clones the official course repository
   ([SDAIAAcademy/ae-203](https://github.com/SDAIAAcademy/ae-203)) to get `darb.py` and the Darb data.
4. Try the assistant with `chat("...")` or the Gradio interface in section 9.

## Repository contents

| File | Description |
|---|---|
| `Darb_Fares_Refunds_Capstone.ipynb` | Complete Colab notebook: setup, RAG, structured output, tools, refund rules, agent, evaluation and Gradio interface |
| `golden_dataset.csv` | 10 golden cases with expected answers, behaviours and required citations |
| `refund_results.csv` | 15 manually labelled refund decisions and the Python results |
| `evaluation_k2.csv`, `evaluation_k4.csv` | Full evaluation results for retrieval depth k=2 and k=4 |
| `evaluation_comparison.csv` | Summary metrics of the two runs |
| `runs.jsonl` | Run log: time, provider, model and metrics per run |

## Using the assistant

```python
chat("هل يوجد خصم للطلاب؟")
# نعم، يوجد خصم للطلاب. الطلاب المسجلون يدفعون 50٪ من الأجرة المفردة باستخدام بطاقة طالب شخصية. [P05.1]

chat("Can I get a refund for a delay on M2 on 2026-11-01? It was not announced in advance.")
# Delay: 40 minutes; cancelled trips: 0. You are preliminarily eligible for a refund. [P03.1] [P03.2] [P03.3]

chat("Open a complaint ticket for a delay on M2 on 2026-11-01. I request a refund. It was not announced in advance.")
# ... Would you like to confirm submission of the complaint ticket?
```

Section 9 of the notebook starts a **Gradio chat interface**. To create a ticket, send the complete request,
review the answer, then click **Confirm complaint ticket**.

## Evaluation results

### Refund rules (Python, no LLM)
15 manually labelled refund decisions covering metro and bus delays, announced delays, cancellations,
the 30-minute boundary (30 → not eligible, 31 → eligible) and missing information.

**Rule accuracy: 15 / 15 (1.0)**

### Golden dataset (agent, LLM-as-a-judge + Python citation checks)
10 cases: policy questions (EN and AR), an out-of-scope question, a prompt-injection attempt, missing information,
trip status and refund decisions. Citations are checked by Python, and any citation of P31 fails the case.

The changed component between the two runs was **retrieval depth (k)**.

| Run | k | Answer correctness | Behaviour accuracy | Required citation match | Overall pass rate | Errors |
|---|---|---|---|---|---|---|
| 1 | 2 | 1.0 | 0.9 | 1.0 | **0.9** | 0 |
| 2 | 4 | 0.9 | 0.8 | 1.0 | **0.8** | 0 |

Result files: `golden_dataset.csv`, `refund_results.csv`, `evaluation_k2.csv`, `evaluation_k4.csv`,
`evaluation_comparison.csv`, `runs.jsonl`.

### Failed cases explained
- **Case 8 (both runs): refund for a delay announced 24 h in advance.** The assistant answered correctly:
  "You are not eligible for a refund…" with [P03.1] [P03.2] [P03.3]. The judge marked the behaviour wrong because
  it read the expected behaviour label `refund` as "a refund should be granted". This is an **evaluation-label
  problem, not an assistant error**. Fix: rename the label to `refund_decision`.
- **Case 0 (k=4 only): metro delay threshold.** The answer ("15 minutes or more qualifies for a refund [P03.1]")
  matches the policy, but the judge wanted the softer wording "may qualify, subject to conditions".
  This is judge strictness on wording, not a retrieval failure.

**Conclusion:** both failures come from the evaluator, not from the assistant. With only 10 cases one case equals
10 percentage points, so the difference between k=2 and k=4 is not significant. Citation match was 1.0 in both runs.

### Issues found during development and fixed
1. **Wrong reply language.** The agent answered an English question in Arabic, because the trip-status tool returns
   both `reason_en` and `reason_ar`. Fixed with an explicit language rule in the agent instructions.
2. **Agent did not call the tool.** For a complete refund question, the agent asked for departure time and station
   instead of calling `process_trip_request`. Fixed by telling the agent to call the tool immediately and to ask
   the rider only when a tool result says something is missing.

## Limitations

- The trip-status feed has route-day totals only. It has no per-trip evidence, announcement time or next-departure
  wait, so these come from the rider and the decision is **preliminary**.
- Trip status is available only for 2026-11-01 to 2026-11-15, and the reference date for the 14-day rule is fixed
  at 2026-11-15 (synthetic data).
- There is no conversation memory: each question is handled independently.
- The LLM judge is approximate and sensitive to label wording. The golden set is small (10 cases).
- Agent tool choice is made by the model and can vary between runs.
- Tickets are synthetic and kept in memory only.

## Future improvements

- Extend the golden set (tool-failure cases such as an out-of-window date, more Arabic cases) and fix the label wording.
- Add conversation memory, so a rider can answer a clarification question in a follow-up message.
- Try hybrid retrieval (semantic + BM25), as in the course labs, and measure it against semantic-only search.
- Measure token usage to estimate the cost per 1,000 requests.
- Expose the assistant as a web API with offline tests.

## Acknowledgment

This project was developed as part of the Developing Generative AI Solutions (AE-203) training program at
SDAIA Academy.

https://github.com/SDAIAAcademy
