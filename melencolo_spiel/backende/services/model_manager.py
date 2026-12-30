
from dataclasses import dataclass
from threading import Lock
from typing import Dict

# ================================================================
# MODEL CONFIGURATION
# ================================================================

@dataclass(frozen=True)
class ModelConfig:

    name: str

    alignment_model: str
    translation_model: str

    translation_pipeline_task: str

    source_spacy: str
    target_spacy: str


@dataclass
class ModelBundle:

    alignment_tokenizer: object
    alignment_model: object

    translator: object

    device: object

    nlp_source: object
    nlp_target: object


# ================================================================
# AVAILABLE MODEL CONFIGURATIONS
# ================================================================
MODEL_REGISTRY: Dict[str, ModelConfig] = {

    "de-en": ModelConfig(
        name="German → English",
        alignment_model="aneuraz/awesome-align-with-co",
        translation_model="Helsinki-NLP/opus-mt-de-en",
        translation_pipeline_task="translation_de_to_en",
        source_spacy="de_core_news_sm",
        target_spacy="en_core_web_sm"
    ),

    "en-de": ModelConfig(
        name="English → German",
        alignment_model="aneuraz/awesome-align-with-co",
        translation_model="Helsinki-NLP/opus-mt-en-de",
        translation_pipeline_task="translation_en_to_de",
        source_spacy="en_core_web_sm",
        target_spacy="de_core_news_sm"
    ),

    "en-it": ModelConfig(
        name="English → Italian",
        alignment_model="aneuraz/awesome-align-with-co",
        translation_model="Helsinki-NLP/opus-mt-en-it",
        translation_pipeline_task="translation_en_to_it",
        source_spacy="en_core_web_sm",
        target_spacy="it_core_news_sm"
    ),

    "it-en": ModelConfig(
        name="Italian → English",
        alignment_model="aneuraz/awesome-align-with-co",
        translation_model="Helsinki-NLP/opus-mt-it-en",
        translation_pipeline_task="translation_it_to_en",
        source_spacy="it_core_news_sm",
        target_spacy="en_core_web_sm"
    )
}


# ================================================================
# MODEL MANAGER
# ================================================================

class ModelManager:

    def __init__(self):

        self._loaded_models = {}

        # Prevent simultaneous loading of models.
        self._lock = Lock()

    def available_models(self):

        return list(MODEL_REGISTRY.keys())

    def is_loaded(self, config_name):

        return config_name in self._loaded_models

    def get_models(self, config_name):

        if config_name not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model configuration: {config_name}"
            )

        # Fast path: models are already loaded.
        if config_name in self._loaded_models:
            return self._loaded_models[config_name]

        with self._lock:

            # Check again after acquiring the lock.
            if config_name in self._loaded_models:
                return self._loaded_models[config_name]

            # Heavy libraries are imported only when needed.
            import torch
            import spacy

            from transformers import (
                AutoModel,
                AutoTokenizer,
                pipeline
            )

            config = MODEL_REGISTRY[config_name]

            print(
                f">>> Loading model configuration: {config.name}",
                flush=True
            )

            try:

                device = torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                )

                # ------------------------------------------------
                # ALIGNMENT MODEL
                # ------------------------------------------------

                print(">>> Loading alignment tokenizer...", flush=True)

                alignment_tokenizer = AutoTokenizer.from_pretrained(
                    config.alignment_model
                )

                print(">>> Loading alignment model...", flush=True)

                alignment_model = AutoModel.from_pretrained(
                    config.alignment_model
                )

                alignment_model.to(device)
                alignment_model.eval()

                # ------------------------------------------------
                # TRANSLATION MODEL
                # ------------------------------------------------

                print(">>> Loading translation model...", flush=True)

                translator = pipeline(
                    config.translation_pipeline_task,
                    model=config.translation_model,
                    device=0 if device.type == "cuda" else -1
                )

                # ------------------------------------------------
                # SPACY MODELS
                # ------------------------------------------------

                print(">>> Loading spaCy models...", flush=True)

                nlp_source = spacy.load(
                    config.source_spacy
                )

                nlp_target = spacy.load(
                    config.target_spacy
                )

                # ------------------------------------------------
                # CREATE MODEL BUNDLE
                # ------------------------------------------------

                bundle = ModelBundle(

                    alignment_tokenizer=alignment_tokenizer,
                    alignment_model=alignment_model,

                    translator=translator,

                    device=device,

                    nlp_source=nlp_source,
                    nlp_target=nlp_target
                )

                # Cache only after successful initialization.
                self._loaded_models[config_name] = bundle

                print(
                    f">>> Model configuration '{config_name}' loaded successfully.",
                    flush=True
                )

                return bundle

            except Exception as error:

                print(
                    f">>> MODEL LOADING ERROR: {error}",
                    flush=True
                )

                raise


# ================================================================
# GLOBAL MODEL MANAGER INSTANCE
# ================================================================

model_manager = ModelManager()
