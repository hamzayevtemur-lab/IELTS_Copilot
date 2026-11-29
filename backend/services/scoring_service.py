import sys
import time
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scoring.model import DebertaIELTSScorer
from src.scoring.train import round_to_ielts_band
from transformers import DebertaV2TokenizerFast

MODEL_DIR = PROJECT_ROOT / "checkpoints" / "deberta_ielts_scorer" / "final_model"
WEIGHTS_PATH = MODEL_DIR / "pytorch_model.bin"
TOKENIZER_JSON = MODEL_DIR / "tokenizer.json"


# IELTS official criteria descriptors
CRITERIA_DESCRIPTORS = {
    "TR": {
        9.0: "Fully addresses all parts of the task with a sophisticated perspective.",
        8.0: "Sufficiently addresses all parts with well-developed ideas and clear position.",
        7.0: "Addresses all parts of the task with a clear position throughout.",
        6.0: "Addresses all parts though some ideas may be inadequately developed.",
        5.0: "Generally addresses task; position may become unclear or lack focus.",
        4.0: "Responds only minimally or tangential to the prompt.",
    },
    "CC": {
        9.0: "Seamless cohesion with effortless progression and skillful paragraphing.",
        8.0: "Sequences information logically; cohesive devices used appropriately.",
        7.0: "Logically organizes information; clear progression throughout.",
        6.0: "Arranges ideas coherently; some cohesion may be mechanical or faulty.",
        5.0: "Presents information with some organization; lacks overall progression.",
        4.0: "Presents information and ideas with limited coherence.",
    },
    "LR": {
        9.0: "Full flexibility and precise use of sophisticated academic vocabulary.",
        8.0: "Wide vocabulary fluently used; skillful handling of collocations.",
        7.0: "Sufficient range of vocabulary allowing flexibility and precision.",
        6.0: "Adequate range of vocabulary for the task; some inaccuracies present.",
        5.0: "Limited vocabulary range; repetitive word choice.",
        4.0: "Basic vocabulary; frequent errors in word choice and spelling.",
    },
    "GRA": {
        9.0: "Wide range of structures with full flexibility and accuracy; rare errors.",
        8.0: "Wide variety of complex structures; majority of sentences error-free.",
        7.0: "Uses a variety of complex structures; produces frequent error-free sentences.",
        6.0: "Mixes simple and complex sentence forms; some grammatical errors occur.",
        5.0: "Limited range of structures; frequent grammatical errors.",
        4.0: "Rare use of subordinate clauses; errors predominate.",
    },
}


def get_descriptor(criterion: str, band: float) -> str:
    """Returns the official IELTS descriptor closest to the awarded band score."""
    descs = CRITERIA_DESCRIPTORS.get(criterion, {})
    available_bands = sorted(descs.keys(), reverse=True)
    for b in available_bands:
        if band >= b:
            return descs[b]
    return descs.get(4.0, "Developing level.")


class ScoringService:
    """
    Singleton service managing the fine-tuned DeBERTa-v3 essay scoring model.
    Loads once on server startup and evaluates essays across the 4 IELTS criteria.
    """

    _instance: Optional["ScoringService"] = None

    def __init__(self):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model: Optional[DebertaIELTSScorer] = None
        self.tokenizer: Optional[DebertaV2TokenizerFast] = None
        self.is_ready = False

    @classmethod
    def get_instance(cls) -> "ScoringService":
        """Returns the global singleton instance."""
        if cls._instance is None:
            cls._instance = ScoringService()
        return cls._instance

    def initialize(self):
        """Loads model weights and tokenizer into memory (called during FastAPI startup)."""
        if self.is_ready:
            return

        print("\n" + "=" * 60)
        print(f"🎯 Loading DeBERTa IELTS Multi-Criteria Scorer on {self.device}...")
        print(f"• Weights Path: {WEIGHTS_PATH}")
        print("=" * 60)

        if not WEIGHTS_PATH.exists():
            raise FileNotFoundError(
                f"Scorer weights not found at {WEIGHTS_PATH}. Please verify the checkpoint extraction."
            )

        # 1. Initialize tokenizer
        if TOKENIZER_JSON.exists():
            self.tokenizer = DebertaV2TokenizerFast(tokenizer_file=str(TOKENIZER_JSON))
        else:
            self.tokenizer = DebertaV2TokenizerFast.from_pretrained(str(MODEL_DIR))

        # 2. Initialize DeBERTa architecture without downloading backbone
        self.model = DebertaIELTSScorer(
            model_name="microsoft/deberta-v3-small", 
            pretrained=False
        ).to(self.device)

        # 3. Load fine-tuned weights
        state_dict = torch.load(WEIGHTS_PATH, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.is_ready = True
        print("✅ DeBERTa IELTS Scorer successfully loaded and ready for evaluation.")

    def score_essay(self, question: str, essay: str) -> Dict[str, Any]:
        """
        Predicts continuous and rounded IELTS band scores across all 4 criteria + overall.
        
        Inputs:
            question: Prompt / Task 2 question
            essay: Candidate's essay draft
            
        Returns:
            dict containing criteria scores, overall score, word count, and evaluation time.
        """
        if not self.is_ready or self.model is None or self.tokenizer is None:
            raise RuntimeError("ScoringService is not initialized. Call initialize() first.")

        start_time = time.time()

        # Word count calculation
        words = essay.strip().split()
        word_count = len(words)
        meets_word_count = word_count >= 250

        # Tokenize question + essay pair: [CLS] question [SEP] essay [SEP]
        inputs = self.tokenizer(
            question.strip(),
            essay.strip(),
            max_length=512,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
            raw_logits = outputs["logits"][0].cpu().numpy()

        # Sanitize predictions if any out-of-bounds
        raw_logits = np.clip(raw_logits, 0.0, 9.0)
        rounded_bands = round_to_ielts_band(raw_logits)

        elapsed_ms = (time.time() - start_time) * 1000.0

        # Raw & rounded mapping:
        # Index 0: TR, 1: CC, 2: LR, 3: GRA, 4: Overall
        tr_raw, cc_raw, lr_raw, gra_raw, overall_raw = [float(x) for x in raw_logits]
        tr_band, cc_band, lr_band, gra_band, overall_band = [float(x) for x in rounded_bands]

        # Calculate standard IELTS overall band: arithmetic average rounded to nearest half band
        calculated_overall = round_to_ielts_band(np.array([(tr_band + cc_band + lr_band + gra_band) / 4.0]))[0]
        # Prefer direct model overall prediction or calculated IELTS average
        final_overall_band = float(overall_band if abs(overall_band - calculated_overall) <= 0.5 else calculated_overall)

        return {
            "overall_band": final_overall_band,
            "overall_raw": round(overall_raw, 2),
            "task_response": {
                "band": tr_band,
                "raw": round(tr_raw, 2),
                "description": get_descriptor("TR", tr_band),
            },
            "coherence_cohesion": {
                "band": cc_band,
                "raw": round(cc_raw, 2),
                "description": get_descriptor("CC", cc_band),
            },
            "lexical_resource": {
                "band": lr_band,
                "raw": round(lr_raw, 2),
                "description": get_descriptor("LR", lr_band),
            },
            "grammatical_range": {
                "band": gra_band,
                "raw": round(gra_raw, 2),
                "description": get_descriptor("GRA", gra_band),
            },
            "word_count": word_count,
            "meets_word_count": meets_word_count,
            "evaluation_time_ms": round(elapsed_ms, 2),
        }
