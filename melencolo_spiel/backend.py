# RESPONSIVE MELENCOLO
print(">>> BACKEND.PY STARTING <<<", flush=True)

# Standard library
import itertools
import random

# FastAPI
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List

from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Application services
from backende.services.model_manager import model_manager

# Routers
from backende.routers.auth import router as auth_router
from backende.routers.games import router as games_router

from backende.services.model_manager import (
    model_manager,
    MODEL_REGISTRY
)

# Threading is needed here.
import threading

selected_pairs = []
tokenizer = None
model = None
device = None

nlp_source = None
nlp_target = None

CHUNK_THRESHOLD = 80
ALIGN_LAYER = 8
THRESHOLD = 1e-3

MODEL_NAME = "aneuraz/awesome-align-with-co"
TRANSLATION_MODEL_NAME = "Helsinki-NLP/opus-mt-de-en"

# Prevent multiple simultaneous requests from loading the same models.
model_loading_lock = threading.Lock()
models_loaded = False

app = FastAPI(title="Word Alignment API")
app.include_router(auth_router)
app.include_router(games_router)
app.mount("/static", StaticFiles(directory="static", html=True), name="static")
# --------- MODEL LOADING ---------- #
@app.on_event("startup")
def load_model():

    print("new startup completed!")
    # print(">>> Loading transformer model...", flush=True)

    # global tokenizer, model, translator, device
    # tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # model = AutoModel.from_pretrained(MODEL_NAME)
    # # model = AutoModelForSeq2SeqLM.from_pretrained(
    # # MODEL_NAME, device_map="auto")
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # translator = pipeline(
    #  "translation_de_to_en",
    #  model="Helsinki-NLP/opus-mt-de-en",
    #  device=0 if torch.cuda.is_available() else -1
    # )
    # model.to(device)
    # model.eval()

    # print(">>> Transformer model loaded", flush=True)
@app.get("/api/language-pairs")
def get_language_pairs():

    return {
        "language_pairs": [
            {
                "id": config_id,
                "name": config.name
            }
            for config_id, config in MODEL_REGISTRY.items()
        ]
    }
@app.get("/api/models/status")
def get_models_status():

    available = model_manager.available_models()

    return {
        "available": available,
        "loaded": {
            name: model_manager.is_loaded(name)
            for name in available
        }
    }
@app.get("/")
def index():
       return FileResponse("static/jammer.html")
def build_game(selected_pairs):
    english_words = [p["en"] for p in selected_pairs]

    game = []

    for pair in selected_pairs:

        correct = pair["en"]

        # All possible distractors except the correct one
        distractors = [w for w in english_words if w != correct]

        # Pick two random distractors
        wrong = random.sample(distractors, k=min(2, len(distractors)))

        # Build the options and shuffle them
        options = wrong + [correct]
        random.shuffle(options)

        game.append({
            "de": pair["de"],
            "en": options,
            "correct": correct
        })

    return game
def split_into_sentences(text):
    doc = nlp_source(text)
    return [sent.text.strip() for sent in doc.sents]
def chunk_text(text):
    words = text.split()

    # Short text: don't touch it
    if len(words) <= CHUNK_THRESHOLD:
        return [text.strip()]

    # Long text: sentence segmentation
    doc = nlp_source(text)
    sentences = [sent.text.strip() for sent in doc.sents]

    chunks = []
    current = []
    current_size = 0

    for sentence in sentences:
        sentence_size = len(sentence.split())

        # Sentence itself is small enough
        if current_size + sentence_size <= CHUNK_THRESHOLD:
            current.append(sentence)
            current_size += sentence_size

        else:
            if current:
                chunks.append(" ".join(current))

            current = [sentence]
            current_size = sentence_size

    if current:
        chunks.append(" ".join(current))

    return chunks
def print_alignment_details(best_alignments):

    print()
    print("=" * 120)
    print("SOURCE DEPENDENCY TREE + TARGET ALIGNMENT")
    print("=" * 120)

    print(
        f"{'SOURCE':<15}"
        f"{'LEMMA':<15}"
        f"{'SOURCE POS':<12}"
        f"{'TARGET POS':<12}"
        f"{'DEP':<15}"
        f"{'HEAD':<15}"
        f"{'TARGET':<20}"
        f"{'SCORE':<10}"
    )

    print("-" * 120)

    for best_alignment in best_alignments:

        print(
            f"{best_alignment['de']:<15}"
            f"{best_alignment['de_lemma']:<15}"
            f"{best_alignment['de_pos']:<12}"
            f"{best_alignment['en_pos']:<12}"
            f"{best_alignment['token_dep']:<15}"
            f"{best_alignment['token_head']:<15}"
            f"{best_alignment['en']:<20}"
            f"{best_alignment['score']:<10.4f}"
        )
def get_best_alignments(
    source_words,
    source_tokens,
    target_words,
    target_tokens,
    source_to_target_scores,
    source_subword_mapping,
    target_subword_mapping
):
    """
    Convert subword-level alignment scores
    into word-level scores.

    Returns the highest-scoring target word
    for each source word.
    """

    source_word_count = len(source_words)
    target_word_count = len(target_words)

    # Word-level score matrix
    word_scores = torch.zeros(
        (source_word_count, target_word_count),
        device=source_to_target_scores.device
    )

    counts = torch.zeros(
        (source_word_count, target_word_count),
        device=source_to_target_scores.device
    )

    # ---------------------------------------------------------
    # Aggregate subword scores -> word scores
    # ---------------------------------------------------------

    for source_subword_idx, source_word_idx in enumerate(source_subword_mapping):

        for target_subword_idx, target_word_idx in enumerate(target_subword_mapping):

            score = source_to_target_scores[
                source_subword_idx,
                target_subword_idx
            ]

            word_scores[source_word_idx, target_word_idx] += score
            counts[source_word_idx, target_word_idx] += 1

    word_scores = word_scores / counts.clamp(min=1)

    # ---------------------------------------------------------
    # Find best target word for each source word
    # ---------------------------------------------------------

    target_token_by_text = {
        token.text: token for token in target_tokens
    }

    source_token_by_text = {
        token.text: token for token in source_tokens
    }

    results = []

    for i, source_word in enumerate(source_words):

        scores = word_scores[i]

        best_target_idx = torch.argmax(scores).item()
        best_score = scores[best_target_idx].item()

        target_word = target_words[best_target_idx]

        # Find corresponding source token
        source_token = source_token_by_text.get(source_word)

        source_pos = source_token.pos_ if source_token is not None else ""
        source_lemma = source_token.lemma_ if source_token is not None else ""
        token_dep = source_token.dep_ if source_token is not None else ""
        token_head = source_token.head.text if source_token is not None else ""
        source_morph = source_token.morph if source_token is not None else ""
        source_tag = source_token.tag_ if source_token is not None else ""

        # Find corresponding target token
        target_token = target_token_by_text.get(target_word)

        target_pos = target_token.pos_ if target_token is not None else ""
        target_morph = target_token.morph if target_token is not None else ""
        target_tag = target_token.tag_ if target_token is not None else ""

        # -----------------------------------------------------
        # Exclude punctuation
        # -----------------------------------------------------

        if source_pos == "PUNCT" or target_pos == "PUNCT":
            continue

        # -----------------------------------------------------
        # German-specific rule: separable verbs
        # -----------------------------------------------------
        # This rule must eventually become a configurable
        # language-specific processing strategy.

        if token_dep == "svp":

            root_head = source_token_by_text.get(token_head)

            if root_head is not None and root_head.pos_ == "VERB":

                source_word = source_word + root_head.lemma_

                target_word = translate_sentence(source_word)

        # -----------------------------------------------------
        # Avoid duplicate source words
        # -----------------------------------------------------

        if any(result["de"] == source_word for result in results):
            continue

        # -----------------------------------------------------
        # POS diagnostics
        # -----------------------------------------------------

        if source_pos != target_pos:

            print("source_pos:", source_pos)
            print("target_pos:", target_pos)
            print("source_morph:", source_morph)
            print("target_morph:", target_morph)
            print("source_tag:", source_tag)
            print("target_tag:", target_tag)

        # -----------------------------------------------------
        # Store result
        # -----------------------------------------------------

        results.append({
            "de": source_word,
            "de_lemma": source_lemma,
            "de_pos": source_pos,
            "en": target_word,
            "en_pos": target_pos,
            "score": best_score,
            "token_dep": token_dep,
            "token_head": token_head
        })

    return results

# ================================================================
# MODEL MANAGER INTEGRATION
# ================================================================

def ensure_models_loaded(language_pair: str):

    global tokenizer, model, translator, device
    global nlp_source, nlp_target, models_loaded
    global torch

    # Retrieve the requested language configuration.
    bundle = model_manager.get_models(language_pair)

    import torch

    tokenizer = bundle.alignment_tokenizer
    model = bundle.alignment_model
    translator = bundle.translator
    device = bundle.device

    nlp_source = bundle.nlp_source
    nlp_target = bundle.nlp_target

    models_loaded = True

    return bundle

# 🔥 CORS — MUST be here
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # OK for dev
    allow_credentials=True,
    allow_methods=["*"],        # <-- THIS enables OPTIONS
    allow_headers=["*"],
)

class AlignRequest(BaseModel):
    text: str
    language_pair: str = "de-en"

class WordPair(BaseModel):
    source: str
    target: str
    confidence: float = 0.0
    source_indices: List[int] = Field(default_factory=list)
    target_indices: List[int] = Field(default_factory=list)

class AlignResponse(BaseModel):
    source_text: str
    target_text: str
    language_pair: str
    pairs: List[WordPair]

def translate_sentence(source_text: str) -> str:
    return translator(source_text)[0]["translation_text"]

def split_words(doc):
    return [token.text for token in doc]

def tokenize_words(words, tokenizer):
    return [tokenizer.tokenize(w) for w in words]

def get_alignment_embeddings(tokens, tokenizer, device):
    # tokenizer.convert_tokens_to_ids(...) turns: ["Das", "Haus", "ist"] into: [1234, 5678, 9012] || It's important not to interpret 1234 as some semantic representation of "Das". It's just an ID
    wid = [tokenizer.convert_tokens_to_ids(x) for x in tokens]
    # prepare_for_model() is preparing those IDs to be fed into the Transformer.Depending on the model/tokenizer, this can involve things such as adding special tokens.
    return tokenizer.prepare_for_model(                                                      
        list(itertools.chain(*wid)),
        return_tensors="pt",                 # it means: "Give me the result as a PyTorch tensor."
        truncation=True
    )["input_ids"].to(device)

def sub2word(tokens):
    ### RE-ASSOCIATES THE SET OF SUBWORDS TO EACH WORD
    sub2word = []
    for i, w in enumerate(tokens):
        sub2word += [i] * len(w)
    return sub2word

def extract_layer_info(ids):
    ### THE ACTUAL VECTOR REPRESENTATION ###
    with torch.no_grad():
        return model(ids.unsqueeze(0), output_hidden_states=True)[2][ALIGN_LAYER][0, 1:-1]

def calculate_word_alignment(src_vec, tgt_vec, src_sub2w, tgt_sub2w):
    scores = torch.matmul(src_vec, tgt_vec.T)
    s2t = torch.softmax(scores, dim=-1)
    t2s = torch.softmax(scores, dim=-2)
    mask = (s2t > THRESHOLD) & (t2s > THRESHOLD)
    aligned = set()
    for i, j in torch.nonzero(mask):
               aligned.add((src_sub2w[i], tgt_sub2w[j]))
    #return aligned
    return aligned, s2t, t2s

def build_word_pairs(best_alignments):
    return [
        {
            "source": best_alignment["de"],
            "target": best_alignment["en"]
        }
        for best_alignment in best_alignments
    ]

def align_sentence(source_text: str):

    # ---------------------------------------------------------
    # 1. Source language analysis
    # ---------------------------------------------------------

    source_doc = nlp_source(source_text)

    source_tokens = list(source_doc)

    source_words = [token.text for token in source_doc]

    # ---------------------------------------------------------
    # 2. Translation
    # ---------------------------------------------------------

    target_text = translate_sentence(source_text)

    # ---------------------------------------------------------
    # 3. Target language analysis
    # ---------------------------------------------------------

    target_doc = nlp_target(target_text)

    target_tokens = list(target_doc)

    target_words = [token.text for token in target_doc]

    # ---------------------------------------------------------
    # 4. Tokenize each word separately
    # ---------------------------------------------------------

    source_subtokens = tokenize_words(source_words, tokenizer)

    target_subtokens = tokenize_words(target_words, tokenizer)

    # ---------------------------------------------------------
    # 5. Flatten
    # ---------------------------------------------------------

    source_ids = get_alignment_embeddings(
        source_subtokens, tokenizer, device
    )

    target_ids = get_alignment_embeddings(
        target_subtokens, tokenizer, device
    )

    # ---------------------------------------------------------
    # 6. Actual vector representation
    # ---------------------------------------------------------

    source_vectors = extract_layer_info(source_ids)

    target_vectors = extract_layer_info(target_ids)

    # ---------------------------------------------------------
    # 7. Re-alignment: subwords -> words
    # ---------------------------------------------------------

    source_subword_mapping = sub2word(source_subtokens)

    target_subword_mapping = sub2word(target_subtokens)

    # ---------------------------------------------------------
    # 8. Alignment
    # ---------------------------------------------------------

    alignment, source_to_target, target_to_source = calculate_word_alignment(
        source_vectors,
        target_vectors,
        source_subword_mapping,
        target_subword_mapping
    )

    # ---------------------------------------------------------
    # 9. Best target token for every source token
    # ---------------------------------------------------------

    best_alignments = get_best_alignments(
        source_words,
        source_tokens,
        target_words,
        target_tokens,
        source_to_target,
        source_subword_mapping,
        target_subword_mapping
    )

    return (
        source_doc,
        target_doc,
        target_text,
        alignment,
        best_alignments
    )

def align_text(source_text: str, language_pair: str):

    ensure_models_loaded(language_pair)

    chunks = chunk_text(source_text)

    all_pairs = []
    translations = []

    for chunk in chunks:

        (
            source_doc,
            target_doc,
            target_text,
            alignment,
            best_alignments
        ) = align_sentence(chunk)

        print_alignment_details(best_alignments)

        translations.append(target_text)

        pairs = build_word_pairs(best_alignments)

        all_pairs.extend(pairs)

    return " ".join(translations), all_pairs

### DASHBOARD ###
@app.post("/align", response_model=AlignResponse)
def align(req: AlignRequest):

    # Validate the requested language configuration.
    available_models = model_manager.available_models()

    if req.language_pair not in available_models:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language pair: {req.language_pair}"
        )

    target_text, pairs = align_text(
        req.text,
        req.language_pair
    )

    return {
        "source_text": req.text,
        "target_text": target_text,
        "language_pair": req.language_pair,
        "pairs": pairs
    }

@app.post("/save_pairs")
async def save_pairs(data: dict):
    global selected_pairs
    selected_pairs = data["pairs"]
    return {"status": "ok"}

@app.get("/game_words")
async def game_words():
    return build_game(selected_pairs)

# Newer tasks to accomplish:
#     - text fragmentation into smaller chunks before translating/processing;
#     - detect trennbare verben
#     - sentence/construct level alignment