# How ModernBookNLP Works

## Scope

This document describes the **production inference pipeline** in the `ModernBookNLP/` package in this repository, with particular attention to the configuration:

```python
from booknlp.english.english_booknlp import EnglishBookNLP

model_params = {
    "pipeline": "entity,quote,coref",
    "model": "big",
    "modern_qa": True,
    "direct_qa": False,
}

booknlp = EnglishBookNLP(model_params)
booknlp.process(input_file, output_directory, book_id)
```

This is the ModernQA **joint-scoring** path. It uses the ModernBookNLP quotation-attribution model, followed by BookNLP's name-resolution and coreference stages.

The document distinguishes three things that are easy to conflate:

1. An **entity mention** is a detected span of text, such as `Borlú`, `the inspector`, or `he`.
2. A **speaker attribution** is a decision that a particular mention span is the speaker of a particular quotation.
3. A **coreference identity** is the ID assigned to mentions judged to refer to the same person or entity.

The production pipeline does not first build complete character identities and then attribute quotations to those identities. With `modern_qa=True`, it attributes each quote to an individual mention **before** name clustering and neural coreference run. The selected mention is subsequently mapped to its final coreference ID.

This description follows the implementation in `ModernBookNLP/booknlp/english/`. It does not describe the separate experimental identity registry or its ablation variants.

## 1. Pipeline at a glance

The execution order in `EnglishBookNLP.process()` is:

```mermaid
flowchart TD
    A["Input book text"] --> B["spaCy tokenization and syntax"]
    B --> C["BERT entity detection"]
    C --> D["Quote boundary detection"]
    D --> E["ModernQA speaker attribution"]
    E --> F["Initial name clustering (NameCoref)"]
    F --> G["Referential-gender inference (GenderEM)"]
    G --> H["Neural coreference (LitBankCoref)"]
    H --> I["Final mention-to-coreference assignments"]
    I --> J["Write .entities"]
    I --> K["Build .book character summaries"]
    E --> L["Selected speaker mention index"]
    L --> M["Look up that mention's final coreference ID"]
    I --> M
    M --> N["Write .quotes"]
```

The relevant implementation is [`english_booknlp.py`](../ModernBookNLP/booknlp/english/english_booknlp.py), especially `EnglishBookNLP.__init__()`, `process()`, and `get_syntax()`.

The pipeline order is significant:

- The entity detector and quote detector run before quotation attribution.
- ModernQA runs before NameCoref, GenderEM, and LitBankCoref.
- LitBankCoref receives the selected speaker mention for quotations and can use that information while resolving mentions inside quotations.
- The final speaker character ID is obtained only after LitBankCoref has assigned coreference IDs.

## 2. Model and configuration selection

### 2.1 The `pipeline` setting

The pipeline string determines which components are enabled. The relevant components are:

| Component | Role |
|---|---|
| `entity` | Detect entity mention spans and types. |
| `quote` | Detect quotation spans and attribute speakers. |
| `coref` | Assign coreference IDs to entity mentions. |

The implementation requires entity detection for quotation attribution, and requires both entity detection and quotation attribution for coreference. In other words, `coref` cannot be run as an independent stage in this pipeline.

### 2.2 The `model` setting

For `model="big"`, the package loads the large BookNLP entity and coreference models:

- `entities_google_bert_uncased_L-6_H-768_A-12-v1.0.model`
- `coref_google_bert_uncased_L-12_H-768_A-12-v1.0.model`

When `modern_qa=True`, the old BookNLP quotation-attribution checkpoint is not downloaded or used.

The default directory for these BookNLP model files is `~/booknlp_models`. The `model_path` parameter can override the directory used by the entity and coreference model loader.

ModernQA has its own model path setting in `modern_qa.py`: it looks under `~/booknlp_models` for either:

- `ModernBERT_T2000.safetensors` for joint scoring.
- `Direct_ModernBERT_T2000.safetensors` for direct scoring.

These checkpoints are downloaded from the configured Hugging Face repository when they are absent. The ModernQA path is defined separately from the `model_path` used by the BookNLP entity and coreference weights.

### 2.3 Joint versus direct ModernQA

The default is `direct_qa=False`, which selects joint scoring.

- **Joint scoring:** a context graph can contain multiple quotes, and the model scores those quotes against the person mentions in the same graph.
- **Direct scoring:** `direct_qa=True` selects the direct checkpoint and transforms the graph into separate inputs, one target quote at a time.

Both modes score quote mentions against individual person-mention spans. Neither mode first groups those candidates into character identities.

If `modern_qa` is omitted, `EnglishBookNLP` defaults it to `False`; that selects the older quotation-attribution implementation described in [Section 11](#11-the-legacy-quotation-attribution-path).

## 3. Stage 1 — Tokenization and linguistic annotation

The input text is processed by spaCy, using `en_core_web_sm` by default. spaCy's built-in NER pipeline is disabled; BookNLP's own trained entity tagger performs entity recognition.

The token objects retain information used by later stages, including:

- Document, sentence, and paragraph positions.
- Token text and lemma.
- Part of speech.
- Dependency relation and syntactic head.
- Byte offsets in the original text.

These annotations are written to `<book_id>.tokens` when entity-related processing is enabled.

The spaCy output is not itself the character recognizer. It supplies tokenization and linguistic features to BookNLP's trained models and later syntax analysis.

## 4. Stage 2 — Entity and mention detection

`LitBankEntityTagger` applies the selected trained entity model to the tokenized book. Its output is an ordered list of mention spans:

```python
(start_token, end_token, category, text)
```

The category combines a mention-form label and an entity-type label.

### 4.1 Mention-form labels

| Label | Meaning | Example |
|---|---|---|
| `PROP` | Proper-name mention | `Tyador Borlú`, `Borlú` |
| `NOM` | Nominal description | `the inspector`, `the man` |
| `PRON` | Pronoun | `he`, `him`, `I` |

### 4.2 Entity-type labels

The type indicates what kind of entity the span is, for example:

- `PER`: person.
- `LOC`, `GPE`, `FAC`: location/place/facility types.
- `ORG`: organization.
- `VEH`: vehicle.

Examples of complete tags are `PROP_PER`, `NOM_PER`, and `PRON_PER`.

At this point, the system has detected mentions; it has not established that different mentions refer to the same character. For example, `Inspector Tyador Borlú`, `Borlú`, `the inspector`, and `he` are four separate detected spans. Their identity relationship is decided by later stages.

Entity detection can make both boundary and category errors. Every downstream stage depends on the mentions it receives, so a missed or incorrectly typed mention can limit what later stages are able to resolve.

Implementation: [`entity_tagger.py`](../ModernBookNLP/booknlp/english/entity_tagger.py).

## 5. Stage 3 — Quote boundary detection

`QuoteTagger.tag()` is a rule-based quote-boundary detector. It does not decide who is speaking.

It counts the quote-symbol types in the token stream and chooses the most frequent available type (double quote, single quote, or em dash). It then scans the tokens, pairs occurrences of the selected symbol, and resets an unfinished quote at a paragraph boundary. The resulting inclusive token ranges are stored in `quotes`, and tokens in those spans are marked as being inside a quotation.

The result is conceptually:

```python
quotes = [
    (quote_1_start_token, quote_1_end_token),
    (quote_2_start_token, quote_2_end_token),
    ...
]
```

Quotation-boundary errors have direct consequences: the attribution model receives the quote spans generated here, and the coreference model uses the resulting in-quote flags.

Implementation: [`litbank_quote.py`](../ModernBookNLP/booknlp/english/litbank_quote.py).

## 6. Stage 4 — ModernQA quotation attribution

This is the speaker-attribution stage selected by `modern_qa=True`.

### 6.1 What it predicts

For each detected quote, ModernQA predicts an **entity-list index**: the index of the person mention it considers to be the quote's speaker.

It does not predict a coreference ID, because coreference IDs have not yet been assigned.

For example, suppose the entity detector produced:

| Entity-list index | Detected mention |
|---:|---|
| 12 | `Inspector Tyador Borlú` |
| 27 | `Borlú` |
| 31 | `the inspector` |
| 45 | `he` |
| 58 | `Dhatt` |

ModernQA compares the quote with the available person mentions and might return `27`. That means “the mention at index 27 is the selected speaker mention”; it does not yet mean “the speaker is character ID 17”.

All `PER` mention forms are represented in the inference graph. The candidates are not restricted to proper names.

### 6.2 Context construction

The graph adapter converts the in-memory token, entity, and quote objects into context graphs. It does not read the final `.entities` or `.quotes` files, because those files are written after the pipeline completes and final coreference IDs are not yet available.

The context-window parameters used by the inference call are:

| Parameter | Value | Meaning |
|---|---:|---|
| `N` | 2,000 | Target document-token window size. |
| `S` | 512 | Window stride; adjacent windows overlap. |
| `K` | 200 | Distance used when constructing quote-to-mention candidate edges. |

Window ends are extended to sentence boundaries. Quotes and mentions are mapped from original document-token spans to ModernBERT subword spans using tokenizer offset mappings.

A quote or mention can therefore appear in more than one overlapping context window. The same original quote may receive scores in several contexts.

### 6.3 Graph contents

The inference adapter creates:

- Context nodes containing tokenized context text.
- Quote nodes, representing quote spans in each context.
- Mention nodes for detected `PER` spans in each context.

Each quote and mention node retains its index in the original book-level list, so a prediction can be mapped back to the corresponding quote or entity mention.

The adapter also creates quote-to-mention candidate edges for mentions within the configured distance and outside the quote's own span. However, an important implementation detail is that the current scoring code does **not** use those edges as a candidate mask. `ModernQA.forward()` selects all mention nodes in the graph component for scoring. Thus, the actual scoring pool is the person mentions represented in that context component, not only the mentions connected by the explicit candidate edges.

The inference graph deliberately has no global character nodes and no mention-to-character coreference edges. Those require coreference IDs, which do not yet exist at this point in the production pipeline.

Implementation:
- [`inp_to_graph.py`](../ModernBookNLP/booknlp/english/inp_to_graph.py)
- [`booknlp_to_graph.py`](../ModernBookNLP/booknlp/english/booknlp_to_graph.py)

### 6.4 How quote–mention scores are calculated

ModernQA uses the `answerdotai/ModernBERT-large` encoder.

For each graph node, the encoder representation at the start and end subword positions is concatenated. A quote node therefore has a quote-span representation, and a mention node has a mention-span representation.

For each quote and mention pair, the model concatenates the two representations and sends the resulting four-hidden-state-width vector through a trained multilayer scoring network:

```
Quote start ─┐
Quote end   ─┴─> quote representation ─┐
                                       ├─> concatenate ─> scoring MLP ─> score
Mention start┐                         │
Mention end  ┴─> mention representation┘
```

The scoring head is defined in `ModernQA`:

```python
self.proj = nn.Sequential(
    nn.Linear(hidden_size * 4, hidden_size * 2),
    nn.BatchNorm1d(hidden_size * 2),
    nn.GELU(),
    nn.Linear(hidden_size * 2, 1),
)
```

The implementation uses the contextualized vectors at the span endpoints. The alternative mean-pooling code in this class is currently commented out.

The model scores mention spans individually. It does not first combine all mentions of `Borlú` into one character representation, and it does not receive NameCoref or LitBankCoref cluster IDs as input.

### 6.5 Selecting a speaker mention

For each quote in a context, ModernQA applies softmax across that context's mention scores and selects the highest-probability mention.

When the quote occurs in multiple overlapping contexts, the implementation keeps the prediction with the highest winning probability among those contexts.

The resulting list is:

```python
attributed_quotations[quote_index] = entity_index
```

The value is an index into the original `entities` list. It is not a character ID.

There is no explicit “none of these mentions” class in this inference scoring step. When a quote has a non-empty usable mention score matrix, the model selects its highest-scoring candidate. A `None` result occurs when no usable prediction is produced, rather than because a calibrated rejection class wins.

The winning softmax probability is calculated relative to the candidates in that context. The code compares these winning probabilities across overlapping contexts, even though the candidate sets can differ.

Implementation: [`modern_qa.py`](../ModernBookNLP/booknlp/english/modern_qa.py), particularly `ModernQA.forward()` and `GraphQuotationAttribution.tag()`.

## 7. Stage 5 — NameCoref: initial name-based clustering

Only after ModernQA has selected speaker mentions does `EnglishBookNLP.process()` call `NameCoref`.

It starts with a reference list aligned to the entity list. Mentions that have not been assigned by the rules begin with the unassigned value `-1`.

NameCoref performs three operations in this production path.

### 7.1 First-person narrator seed

Mentions of `I`, `me`, `my`, and `myself` that occur outside quotations are assigned coreference ID `0`.

This is a special narrator seed. It does not, by itself, establish that ID `0` is the same person as a detected proper-name cluster. In particular, there is no general production rule here that automatically links the narrator seed to the name `Borlú`.

### 7.2 Identical non-person proper mentions

Non-person proper mentions are grouped by the exact lowercased mention text and entity type. For example, identical proper location mentions can receive the same initial reference.

### 7.3 Named-person matching

For `PROP_PER` mentions, the name-clustering code:

1. Extracts name-bearing capitalized noun/proper-noun tokens and recognized honorifics from the mention.
2. Uses the bundled `aliases.txt` mapping to expand known nickname/alias forms.
3. Generates possible sub-name variants, such as parts and subsets of a longer name.
4. Suppresses shorter name forms that are subsets of more complete forms, where the canonicalized token sets match.
5. Assigns mentions to candidate name forms using their occurrence counts and the recency of the last assigned mention.
6. Merges clusters when the smaller cluster's mention-phrase counts are more than 90% represented in the larger cluster.

The intended result is that compatible mentions such as `Inspector Tyador Borlú`, `Tyador Borlú`, and `Borlú` can receive the same reference ID.

This is a rule-based name-resolution stage. It is not a general semantic resolution of all descriptions and pronouns. For example, a `NOM_PER` mention such as `the inspector` is not a named-person mention for this stage.

It is also important that name resolution is not guaranteed to be perfect. Name subsets, aliases, repeated short names, and the recency/count heuristic can create both missed merges and incorrect merges.

Implementation: [`name_coref.py`](../ModernBookNLP/booknlp/english/name_coref.py), especially `cluster_narrator()`, `cluster_only_nouns()`, and `name_cluster()`.

## 8. Stage 6 — GenderEM: referential-gender inference

After initial name clustering, `GenderEM` estimates referential-gender categories from the pronouns used near mentions and the initial reference assignments.

The default categories are:

- `he / him / his`
- `she / her`
- `they / them / their`
- `xe / xem / xyr / xir`
- `ze / zem / zir / hir`

The categories can be overridden through `referential_gender_cats`.

The implementation describes this as referential gender: it estimates which pronoun category the text uses to refer to an entity. It is not an inference of a character's gender identity.

It uses an IBM Model 1-style expectation-maximization procedure to align entity representations with nearby gendered pronoun tokens, with optional term-level priors. The resulting information is passed to LitBankCoref as a compatibility signal. After coreference, the gender estimates are updated using the final assignments.

GenderEM does not decide who speaks a quotation and does not create the principal name clusters.

Implementation: [`gender_inference_model_1.py`](../ModernBookNLP/booknlp/english/gender_inference_model_1.py).

## 9. Stage 7 — LitBankCoref: neural mention coreference

This is the main neural coreference stage. It receives:

- The detected mentions.
- The initial references produced by NameCoref.
- The referential-gender information.
- The quote-to-speaker mention indices produced by ModernQA.
- The detected quote spans.

The default setting is:

```python
pronominalCorefOnly = True
```

It can be changed using the `pronominalCorefOnly` model parameter.

### 9.1 How the quote speaker is supplied to coreference

Before running the coreference model, `LitBankCoref.test()` visits the detected mentions inside each quote. It sets the mention's `quote_mention` field to the entity-list index selected by ModernQA for that quote.

This is the hand-off between the two models:

```
ModernQA:
    quote -> selected speaker mention index

LitBankCoref:
    in-quote mention -> selected speaker mention index
    selected speaker mention -> its current/final coreference assignment
```

The selected speaker index is a mention pointer, not a coreference ID.

### 9.2 Mention representations and processing order

LitBankCoref converts the document into model input sequences and represents each detected entity mention using contextual token representations and span features. Its mention representation includes start and end token representations, an attention-weighted representation over the span, a mention-width embedding, and a quote-status embedding.

It processes mentions in two passes:

1. Mentions outside quotations.
2. Mentions inside quotations.

This order makes the assignments for many outside-quote speaker mentions available before the model processes quoted pronouns.

### 9.3 Existing name assignments are preserved

If NameCoref has already assigned a reference ID to a mention, the neural model preserves that assignment and skips the mention as a new coreference decision.

Thus, LitBankCoref does not freely reconsider all name clusters from scratch. The name-based assignments are used as initial fixed identities.

### 9.4 Default behavior for unresolved non-pronouns

With the default `pronominalCorefOnly=True`, an unresolved non-pronominal mention is assigned a new ID rather than being resolved by the neural mention-pair model.

For example, if `the inspector` was not assigned by NameCoref, the default neural coreference pass does not generally link it to `Borlú`. It receives its own ID.

If `pronominalCorefOnly=False`, non-pronominal mentions can also be considered by the neural coreference model.

This is an important limitation of the default configuration: although the entity detector identifies nominal descriptions, the default LitBankCoref model is not asked to resolve all such descriptions to named characters.

### 9.5 Pronoun antecedent candidates

For each unresolved pronoun, the model considers a restricted set of mention antecedents.

The code sets `MAX_PREVIOUS_MENTIONS=20`.

- For a mention outside a quote, candidates are preceding mentions outside quotes.
- For a mention inside a quote, candidates include preceding mentions and can also include up to ten following mentions that are outside quotes. The final candidate list is restricted to the nearest 20 mention positions.

For each current-mention/candidate pair, the model combines:

- The current and candidate mention representations.
- Their elementwise product.
- Mention-distance features.
- Span-nesting features.
- A same-speaker feature for mentions inside quotations.
- Unary mention scores.

The same-speaker feature uses the coreference assignment of the quote's selected speaker mention when that assignment is available:

- Same coreference ID as the selected speaker: positive same-speaker value.
- Different coreference ID: different-speaker value.
- No quote-speaker reference available: unknown value.

The model then ranks candidate antecedents and checks compatibility. The referential-gender conflict check is applied to single-token mentions when the candidate identity has a gender estimate. The code also contains an entity-type consistency check, but that check appears defective in the current implementation: `add_property()` stores the category under the dictionary key `ner_cat`, while `is_compatible()` tests whether the category string itself is a key. As written, that condition will normally be false, so the entity-type check does not appear to enforce the intended restriction.

### 9.6 How a new coreference ID is chosen

At inference time, the model examines candidate scores in descending order. A candidate must have a positive pair score and pass the compatibility checks. The first candidate that passes is used as the antecedent's coreference ID.

If no candidate passes, a new coreference ID is created.

This means the neural model is not simply linking every pronoun to the nearest preceding mention. It scores a restricted candidate list and can decide to start a new cluster.

### 9.7 First-person pronouns inside quotations

There is a special rule for `I`, `me`, `my`, and `myself` inside a quote.

If the quote has a selected speaker mention and that speaker mention already has an assignment, the first-person pronoun is assigned directly to the speaker's coreference ID.

For example:

```
ModernQA selects the mention "Borlú" as the speaker
                         |
                         v
LitBankCoref processes "I" inside that quote
                         |
                         v
"I" receives the selected speaker mention's coreference ID
```

The condition that the speaker mention already has an assignment matters. The rule cannot copy an ID that is not yet available.

Other pronouns inside quotes are resolved by the coreference model, with the same-speaker feature available as an input.

Implementation:
- [`litbank_coref.py`](../ModernBookNLP/booknlp/english/litbank_coref.py)
- [`bert_coref_quote_pronouns.py`](../ModernBookNLP/booknlp/english/bert_coref_quote_pronouns.py)

### 9.8 Final identical-nominal merging

After the neural pass, `NameCoref.cluster_noms()` groups identical `NOM` mention strings by mapping their assignments together.

This is a surface-form rule, not a semantic determination that two identical descriptions necessarily refer to the same individual. For example, two mentions of `the man` can refer to different people in different parts of a book. The implementation nevertheless applies the same-string merge.

The final result is checked for remaining `-1` assignments; the code exits if any remain.

## 10. Stage 8 — Final outputs

The final assignment list is aligned with the original entity list. Each entity mention now has a coreference ID.

### 10.1 `<book_id>.entities`

This file contains the final coreference assignment for every detected entity mention:

| Column | Meaning |
|---|---|
| `COREF` | Final coreference ID. |
| `start_token`, `end_token` | Inclusive mention span in document tokens. |
| `prop` | Mention form: `PROP`, `NOM`, or `PRON`. |
| `cat` | Entity type, such as `PER`, `LOC`, or `ORG`. |
| `text` | Detected mention text. |

Mentions with the same final `COREF` value are the mentions the pipeline has grouped into the same identity. That is the character/entity identity used by downstream consumers.

For example, if `Inspector Tyador Borlú`, `Borlú`, and `he` all have `COREF=17`, they are in the same final coreference cluster. The mention text does not have to repeat the full character name for it to inherit that identity.

### 10.2 `<book_id>.quotes`

This file contains:

- Quote start and end token positions.
- The start and end positions of the selected speaker mention.
- The selected speaker mention text.
- The selected speaker's final coreference ID (`char_id`).
- The quote text.

The `char_id` is populated after LitBankCoref has assigned final IDs. The code effectively performs:

```python
mention = attributed_quotations[quote_index]
speaker_id = assignments[mention]
```

This is the two-stage mapping:

1. ModernQA selects an entity mention.
2. The final assignment list maps that mention to a coreference identity.

A correct final `char_id` therefore depends on both the speaker-mention prediction and the final coreference assignment of that mention.

### 10.3 `<book_id>.book`

The `.book` JSON file is a character-oriented summary built by `get_syntax()`.

It:

- Considers detected `PER` mentions.
- Groups them by final coreference ID.
- Includes an entry only when the ID has more than one detected person mention.
- Records proper-name, common-noun, and pronoun forms and their frequencies.
- Records referential-gender information when available.
- Collects selected syntactic relations, including agent, patient, modifier, and possessive evidence.

Consequently, the number of entries in `.book` is not a count of every entity ID or every person-like phrase in `.entities`. It is the number of recurring person clusters that pass the summary's minimum mention-count condition.

### 10.4 `<book_id>.book.html`

The HTML file presents named characters and major entity summaries, along with the text and annotation output used by the BookNLP visualization/reporting path.

### 10.5 `<book_id>.tokens`

The token file contains the token-level linguistic annotation described in Section 3.

The output-writing logic is in [`english_booknlp.py`](../ModernBookNLP/booknlp/english/english_booknlp.py).

## 11. The legacy quotation-attribution path

If `modern_qa` is omitted or set to `False`, the package uses the older `QuotationAttribution` class in `bert_qa.py`, rather than `GraphQuotationAttribution`.

This is not the ModernQA path described above.

The legacy model builds a separate text representation around each quote:

- It looks up to 50 non-quoted tokens before and after the target quote, subject to subword-length limits.
- It removes the text inside quotations from the representation and inserts a special `[QUOTE]` marker for the target.
- Other quotations are represented with `[ALTQUOTE]` markers.
- Person mentions outside quotes are candidate speakers.
- Earlier quotations can also be candidates, allowing the model to attribute a quote to another quote and resolve the chain to an entity mention.
- It sorts candidates by distance and retains up to ten closest candidates.

The legacy model then uses the older BERT speaker-identification model to rank those candidates.

Both the legacy and ModernQA quotation-attribution paths return an entity-list index for the selected speaker mention. The later NameCoref and LitBankCoref stages then follow the same general hand-off: the selected mention is used to provide quote-speaker information to coreference, and the selected mention's final coreference ID is written to the `.quotes` file.

Implementation: [`bert_qa.py`](../ModernBookNLP/booknlp/english/bert_qa.py).

## 12. What the architecture implies

The following are properties of the current implementation, not proposed changes.

### 12.1 Speaker attribution is mention-level, not character-level

ModernQA compares a quote with individual `PER` mention spans. It does not score a pre-existing character cluster, aggregate the mentions of a character, or use the character's canonical name as an identity representation.

The coreference cluster is built later. The selected speaker mention is then mapped to that cluster.

### 12.2 Coreference cannot automatically repair an incorrect speaker mention

If ModernQA selects a mention belonging to the wrong character, the `.quotes` file will use the final coreference ID of that selected mention. Coreference can give the selected mention an identity, but the later mapping does not independently reconsider who spoke the quote.

### 12.3 The default coreference model mainly resolves pronouns

NameCoref handles named-person variants. LitBankCoref preserves its initial assignments and, by default, uses the neural model for unresolved pronouns rather than unresolved nominal descriptions.

Thus, detecting a phrase such as `the inspector` does not guarantee that it will be linked to the `Borlú` cluster.

### 12.4 The narrator is not automatically the named protagonist

Unquoted first-person narrator pronouns are assigned to coreference ID `0`. The ordinary production code shown here does not generally merge this ID with a named-person cluster such as `Borlú`. A narrator/name identity link should therefore not be assumed merely because the book is written in first person.

### 12.5 Identical words are not always identical entities

The post-coreference nominal merge uses identical `NOM` text. The same nominal description can refer to different people in different contexts, so this rule can merge mentions based on wording rather than a fully contextual identity decision.

### 12.6 The final character list is a filtered summary

The `.book` output is built from recurring `PER` clusters. Its entry count should not be confused with the number of detected entity mentions, the number of all coreference IDs, or the number of labelled entries in any separate experimental registry.

## 13. Principal source files

| File | Responsibility |
|---|---|
| [`english_booknlp.py`](../ModernBookNLP/booknlp/english/english_booknlp.py) | Model selection, pipeline orchestration, output writing, character summaries. |
| [`entity_tagger.py`](../ModernBookNLP/booknlp/english/entity_tagger.py) | Trained entity/mention detection. |
| [`litbank_quote.py`](../ModernBookNLP/booknlp/english/litbank_quote.py) | Rule-based quotation-boundary detection. |
| [`modern_qa.py`](../ModernBookNLP/booknlp/english/modern_qa.py) | ModernBERT quote-to-mention scoring and prediction selection. |
| [`inp_to_graph.py`](../ModernBookNLP/booknlp/english/inp_to_graph.py) | Runtime context/quote/mention graph construction. |
| [`booknlp_to_graph.py`](../ModernBookNLP/booknlp/english/booknlp_to_graph.py) | Shared context creation and graph utilities. |
| [`name_coref.py`](../ModernBookNLP/booknlp/english/name_coref.py) | Rule-based name clustering and identical nominal merging. |
| [`gender_inference_model_1.py`](../ModernBookNLP/booknlp/english/gender_inference_model_1.py) | Referential-gender inference. |
| [`litbank_coref.py`](../ModernBookNLP/booknlp/english/litbank_coref.py) | Coreference wrapper and quote-speaker hand-off. |
| [`bert_coref_quote_pronouns.py`](../ModernBookNLP/booknlp/english/bert_coref_quote_pronouns.py) | Neural mention-pair coreference model and speaker-aware pronoun features. |
| [`bert_qa.py`](../ModernBookNLP/booknlp/english/bert_qa.py) | Legacy quotation-attribution implementation. |

## Summary

For the `modern_qa=True` configuration, the production system works in this order:

1. Detect tokens and linguistic features.
2. Detect entity mentions, including proper names, nominal descriptions, and pronouns.
3. Detect quotation spans.
4. Use ModernQA to select an individual person-mention span for each quote.
5. Build initial narrator and named-person reference IDs.
6. Infer referential gender.
7. Use LitBankCoref to preserve initial IDs and resolve eligible unresolved pronouns, using quote-speaker information as a feature and directly linking eligible first-person quoted pronouns to the selected speaker.
8. Map each selected speaker mention to its final coreference ID and write the annotation files.

The key distinction is that **ModernQA selects a mention; coreference assigns that mention to an identity**. In the current architecture, these are separate stages, executed in that order.
