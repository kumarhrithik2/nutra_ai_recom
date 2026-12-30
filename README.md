# nutra_ai_assess: AI-driven nutrition assessment (Gemini) with code-enforced safety

Gemini reads the questionnaire and decides which nutrients may matter for that person (not limited to a list),
suggests foods, and says what information is missing. Python checks everything the AI says and alone decides
safety, products and wording limits. Nothing is ever called a confirmed deficiency.

    python -m venv venv && venv\Scripts\activate        (Windows)    pip install -r requirements.txt
    copy .env.example .env                               (LLM_PROVIDER=fake works offline)
    pip install -r requirements-dev.txt   (once, for the PDF tests)
    python -m pytest -q                                  (60 tests, all offline)
    python ingest.py                                     (PDFs, product files AND your product table; re-run after changes)
    python ask.py                                        (answer in the terminal; asks the extra questions the AI wants)
    python assess.py data/samples/vegan_desk.json [--json]

Real Gemini: set LLM_PROVIDER=gemini, GEMINI_API_KEY, GEMINI_MODEL in .env, then `python ingest.py` and `python ask.py`.
Embeddings are OFF by default (EMBED_PROVIDER=none): search uses keyword ranking and nothing is sent to an embedding API.

## How an assessment runs
1. Form validated; emergency wording / prompt injection stops here (no AI call).
2. **AI call 1 (assess):** profile + nutrient menu + the questions not yet answered -> relevant nutrients
   (confidence low/moderate only, each citing the answers it used), missing information, new question ideas.
   Code rejects anything citing unanswered fields, unknown keys or banned wording (one retry, then "unavailable").
3. **Code, per nutrient:** condition hold (e.g. kidney disease + vitamin D -> no food or product advice, see a doctor),
   safe candidate foods (diet, allergies, conditions), product screening (age, allergy, diet, blood thinners, medicines),
   lookup of company research passages.
4. **AI call 2 (write):** explanations, food tips (only from the safe list), product wording. Guardrails check it;
   on failure the validated reasoning from call 1 is shown instead.
5. Output: **General assessment** (no lab report needed) and a separate **Laboratory-supported assessment**.
   A nutrient with company research is labelled "company research" (with PDF page refs); otherwise "general nutrition knowledge".
   Products appear only at moderate confidence with a clean safety check, as "an option to discuss with your doctor".

Statuses: ok, fallback, needs_more_information, consult_doctor ("Please consult a doctor."), no_needs_found,
unavailable, invalid, emergency, refused.

## Your files (all in data/)
- `questions.json`  question bank the AI may ask for. `data/suggested_questions.jsonl` collects new questions the AI
  thinks would help: review it and add the useful ones to the form.
- `foods.json` food sources with diet / allergen / avoid-condition tags. `vocabulary.json` nutrient keys, diets, allergens.
- `nutrient_safety.json` per-nutrient cautions from the research guides. `safety_policy.json` how "unknown" answers are treated.
- `assess_guard_rules.json` banned wording (cure claims, "medically necessary", diagnosis wording, unlisted products).
- Products: `data/products.csv` (or a JSON list; set PRODUCTS_TABLE). One row per product; column names are matched
  flexibly (see `product_table.py` ALIASES): product_id, name, status, price_inr, serving, nutrients, ingredients,
  intended_use, allergens, diet_suitable, min_age, caution_conditions, contraindicated_with, interacts_with, medicine_caution.
  Lists may use ; , or |. From code: `store.ingest_rows(rows)`. Unchanged rows are skipped; rows missing from the table are removed.
- Lab values: `lab_results = {"vitamin_d": {"value": 12, "unit": "ng/mL", "ref_low": 30, "ref_high": 100}}`. The range printed on the
  customer's own report is required, so the app carries no cut-offs.

All sample products, research notes, foods and safety rules are PLACEHOLDERS: have a pharmacist / clinician review them.
Tests use a frozen copy of the data in tests/fixtures/, so changing data/ never breaks them.

## Your real product list
`data/products.csv` is your actual product file, exactly as you sent it (Standardized_Product_ID, Disease, Nutrient, Ingredient,
Product Brand Name; 93 rows). The same ID repeats once per disease, so `ingest.py` merges those rows into one product (57 products):
nutrients and diseases are combined, and when the rows disagree (different ingredient lines or names) the longest ingredient list is
used and a WARNING is printed so you can correct the table. Replace the file with your database export whenever you like; the
column names above are recognised.

`data/product_safety.csv` (optional, matched by product id) holds the columns your table does not have: allergens, diet_suitable,
min_age, caution_conditions, contraindicated_with, interacts_with, medicine_caution. The cautions in it are MY SUGGESTIONS (blood thinners
for omega-3 / vitamin E / K2 / curcumin / green tea, pregnancy, kidney, diabetes, thyroid ...). They only make recommendations more
conservative, but a pharmacist must confirm them. `review_note` lists the data problems I noticed. A blank cell means "unknown", never "none".
Until diet and allergen cells are filled:
- a product without diet info is withheld from vegetarian / vegan / eggetarian customers (`product_diet_unknown` in safety_policy.json: "exclude" or "caution");
- a product without allergen info is withheld from customers who listed an allergy, and others see a "check the ingredient list" caution (`product_allergens_unknown`).
Melatonin, berberine, green tea, alpha-lipoic acid, amino acids and similar items are stored but never offered as a possible
deficiency (`product_only` in vocabulary.json).

## Amount check (no serving size needed): `dose_review.py`
Your table lists compounds and amounts but no serving size, so the AI judges the amounts for each person, using ONLY your research
documents. For every product that survived the other checks, one extra AI call is given the customer's profile, the product's ingredient
lines and the research passages about that nutrient, and answers per product: within / above / cannot judge. Code keeps a product only if
the AI quotes a passage that really exists in those documents, the quote contains a number, and the verdict is "within". Above, cannot
judge, a made-up quote, a broken reply or the AI being unavailable all mean no product (the customer gets foods and "see a doctor").
The AI can therefore only hold a product back. It does not replace the pharmacist-confirmed upper limit in the evidence cards, which
is still checked by code first. The listed amount is treated as one day's amount, because the table has no serving size. Switch it off with
`"dose_review": "off"` in safety_policy.json. Cost: one extra call per assessment, only when a product would be shown.

## Loading the catalogue under API rate limits (`python ingest.py`)
Documents are read first, then embeddings are sent in small groups (`EMBED_BATCH_SIZE`, also capped by `EMBED_BATCH_TOKENS`) with
`EMBED_PAUSE_SECONDS` (120) between groups. Every group is saved as soon as it succeeds, so Ctrl+C, a crash or a quota error loses
nothing: run `python ingest.py` again and only the chunks still missing are sent. An HTTP 429 is waited out (120 s, then 240 s, then
360 s) before the run pauses. `EMBED_DAILY_BUDGET` (800 of the free 1000/day) stops ingestion cleanly when reached and keeps the rest
for search queries; the count resets with Google's daily quota. Until everything is embedded, assessments still work with keyword search.

### Embedding somewhere else (no quota on the app's key)
    python ingest.py --export chunks.jsonl              (app: the chunks that still need a vector)
    python embed_file.py chunks.jsonl vectors.jsonl     (any machine/key with the same EMBED_MODEL and EMBED_DIMS; resumable)
    python ingest.py --import vectors.jsonl             (app: loads the vectors; chunks are matched by content hash)
Searches still embed one short query each at run time, so the app keeps a Gemini key; that costs a handful of requests per assessment.


## Evidence cards (what decides whether a product may be shown)
Where the PDFs actually enforce safety. One card per nutrient in `data/evidence_cards.json`: kind (essential / nutraceutical), risk
factors with machine-checkable matches against the customer's answers, supplement_without_lab, confirmed upper limit, approved flag.
1. `python ingest.py`                         (loads the PDFs)
2. `python build_cards.py`                    (drafts cards from the PDFs, no AI; existing cards are never overwritten)
3. `python build_cards.py --list` / `--show iron`   then your pharmacist edits `data/evidence_cards.json`:
   check `kind`, every risk factor's `match`, `supplement_without_lab`, and set `upper_limit.confirmed` to true where the amount is right
4. `python build_cards.py --approve iron,zinc --by "Dr Name"`
A product is shown for a nutrient only when ALL hold: the AI rated it "moderate", its card is approved, the nutrient is essential and
not marked "not_supported" without a lab test, at least one documented risk factor matches the customer's answers, the product passes
the safety rules, and its listed amount is within the confirmed upper limit (safety_policy.json `dose_over_limit`).
A nutrient whose card has risk-factor matches but none fit this customer is dropped. A nutrient with no card gets food advice only.
Until cards are approved no product is shown (`evidence_cards_require_approval`: set to false only to try drafts).
A low lab value can open a product for an approved card without a risk-factor match.

## Optional general questionnaire (`general_questionnaire.py`)
The AI asks up to 5 simple extra questions (2 rounds) whose answers would improve the suggestions; identifiers and diagnosis wording are
rejected. It is standalone: it imports only llm.py and config.py, knows nothing about the assessment form or labs. `ask.py` uses it inside
try/except, so deleting the file removes the feature. Answers travel as `form["extra_answers"] = [{"question", "answer"}]`, which the
recommender adds to the profile as extra context. For your own UI: `GeneralQuestionnaire().next_questions(known, goal, asked)`.

## Turning embeddings on later
Set `EMBED_PROVIDER=gemini` (plus EMBED_MODEL / EMBED_DIMS) and run `python ingest.py`; the rate-limited batching, `--export` /
`embed_file.py` / `--import` described above then apply. No other code changes.

## Diet classification and fewest products
* The product table's diet column (`Dietry Classification`: "Veg / Vegan", "Likely Non-Veg (Conditional)", "Likely Non-Veg / Veg (Conditional)")
  is read by `product_table.parse_diet`. Non-veg products are never offered to vegetarians or vegans. A *conditional* product is shown to
  vegetarians/eggetarians only with a "check the label" caution (policy `product_diet_conditional`: `caution` | `exclude`); never to vegans.
  Repeated rows for one product ID with different diet values: the least-suitable value wins and a warning is printed by `ingest.py`.
* `bundle.py` picks the fewest products. A product can cover a need the company lists it for, or one it contains at or above the
  reference amount in `data/reference_intakes.json` (draft adult values: pharmacist to confirm). Only products that already passed every
  safety, evidence-card and amount check are considered. `max_products_total` (default 3, 0 = off) caps the list.
  `assess.py` prints "RECOMMENDED PRODUCTS" first.

## Libraries (what we use instead of hand-written code)
| Job | Library |
|---|---|
| Gemini chat, structured JSON replies | `langchain-google-genai` (`ChatGoogleGenerativeAI.with_structured_output`) + Pydantic models in `schemas.py` |
| Prompts | `langchain-core` `ChatPromptTemplate` (`prompts.py`) |
| Retries / timeouts | built into the LangChain model (`LLM_MAX_RETRIES`); our own `with_feedback` only re-asks when the *content* fails a safety check |
| Embeddings (optional) | `langchain-google-genai` `GoogleGenerativeAIEmbeddings` behind `embeddings.Embedder` |
| PDF reading, chunking | `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `MarkdownHeaderTextSplitter` |
| Settings / .env | `pydantic-settings` (`config.py`) |
Deliberately kept as our own code: the SQLite catalogue store, the nutrient/section tagger for the research PDFs, and all guardrails and
safety gates (they are the product's safety layer, not generic AI plumbing). `fake_llm.py` is an offline chat model (LLM_PROVIDER=fake) for tests.
