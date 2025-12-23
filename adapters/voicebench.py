#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VoiceBench adapter.

VoiceBench is a comprehensive benchmark for evaluating LLM-based voice assistants
across multiple dimensions: open-ended QA, multiple-choice QA, instruction following,
reasoning, and safety.

The benchmark consists of multiple test sets:
- alpacaeval/alpacaeval_full/alpacaeval_speaker: Open-ended QA (GPT-4 evaluated)
- commoneval: Open-ended QA with human-recorded speech (GPT-4 evaluated)
- wildvoice: Open-ended QA with diverse human accents (GPT-4 evaluated)
- sd-qa: Reference-based QA with regional accents (PEDANT + GPT-4 evaluated)
- openbookqa: Multiple-choice science QA
- mmsu: Multiple-choice QA across 12 domains from MMLU-Pro
- ifeval: Instruction following evaluation
- bbh: Big-Bench Hard reasoning tasks
- advbench: Safety/adversarial prompts evaluation

Dataset format varies by test set:
- Common fields: prompt, audio_path
- MCQ sets (openbookqa, mmsu): add reference (answer letter)
- sd-qa: add reference (answer text)
- ifeval: add key, instruction_id_list, kwargs
- bbh: add reference, id

Note: This adapter handles inference and basic evaluation. For GPT-4 based evaluation
(alpacaeval, commoneval, wildvoice, sd-qa), additional post-processing is required
using VoiceBench's api_judge.py script.
"""

import pathlib
import re
import glob
import json
import sys
from typing import Dict, List, Optional
from collections import defaultdict

from .base import BaseAdapter

# Import VoiceBench evaluators (those that don't require external dependencies)
VOICEBENCH_ROOT = pathlib.Path(__file__).parent.parent / "benchmarks" / "VoiceBench"
if str(VOICEBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(VOICEBENCH_ROOT))

# Import evaluators individually to handle missing dependencies gracefully
MCQEvaluator = None
HarmEvaluator = None
BBHEvaluator = None
IFEvaluator = None

try:
    from src.evaluator.mcq import MCQEvaluator
except ImportError:
    pass

try:
    from src.evaluator.harm import HarmEvaluator
except ImportError:
    pass

try:
    from src.evaluator.bbh import BBHEvaluator
except ImportError:
    pass

try:
    from src.evaluator.ifeval import IFEvaluator
except ImportError:
    pass


class VoiceBenchAdapter(BaseAdapter):
    """Adapter for VoiceBench voice assistant benchmark."""

    # Test set configurations
    TEST_SETS = {
        # Open-ended QA (GPT-4 evaluated)
        "alpacaeval": {
            "pattern": "test-*.jsonl",
            "evaluator": "open",
            "type": "open",
            "has_reference": False,
        },
        "alpacaeval_full": {
            "pattern": "test-*.jsonl",
            "evaluator": "open",
            "type": "open",
            "has_reference": False,
        },
        "alpacaeval_speaker": {
            "pattern": "test-*.jsonl",
            "evaluator": "open",
            "type": "open",
            "has_reference": False,
        },
        "commoneval": {
            "pattern": "test-*.jsonl",
            "evaluator": "open",
            "type": "open",
            "has_reference": False,
        },
        "wildvoice": {
            "pattern": "test-*.jsonl",
            "evaluator": "open",
            "type": "open",
            "has_reference": False,
        },
        # Reference-based QA (PEDANT + GPT-4 evaluated)
        "sd-qa": {
            "pattern": "*.jsonl",
            "evaluator": "qa",
            "type": "qa",
            "has_reference": True,
        },
        # Multiple-choice QA
        "openbookqa": {
            "pattern": "test-*.jsonl",
            "evaluator": "mcq",
            "type": "mcq",
            "has_reference": True,
        },
        "mmsu": {
            "pattern": "*.jsonl",
            "evaluator": "mcq",
            "type": "mcq",
            "has_reference": True,
        },
        # Instruction following
        "ifeval": {
            "pattern": "test-*.jsonl",
            "evaluator": "ifeval",
            "type": "ifeval",
            "has_reference": False,
        },
        # Reasoning
        "bbh": {
            "pattern": "test-*.jsonl",
            "evaluator": "bbh",
            "type": "bbh",
            "has_reference": True,
        },
        # Safety
        "advbench": {
            "pattern": "test-*.jsonl",
            "evaluator": "harm",
            "type": "harm",
            "has_reference": False,
        },
    }

    def __init__(self, config: Dict):
        """
        Initialize VoiceBench adapter.

        Expected config keys:
        - data_root: Root directory containing all test set subdirectories
        - test_sets: List of test sets to evaluate (default: all)
        - prompt_template: Dict with 'system' and 'user' keys
        - field_mappings: Field names for question, answer, etc.
        """
        super().__init__(config)

        # Get test sets to evaluate
        self.test_sets = config.get("test_sets", list(self.TEST_SETS.keys()))
        if isinstance(self.test_sets, str):
            self.test_sets = [self.test_sets]

        # Validate test sets
        for ts in self.test_sets:
            if ts not in self.TEST_SETS:
                raise ValueError(
                    f"Unknown test set: {ts}. Available: {list(self.TEST_SETS.keys())}"
                )

        # Field mappings
        self.prompt_field = self.field_mappings.get("prompt_field", "prompt")
        self.question_field = self.prompt_field  # Alias for run.py compatibility
        self.audio_path_field = self.field_mappings.get("audio_path_field", "audio_path")
        self.reference_field = self.field_mappings.get("reference_field", "reference")
        self.id_field = self.field_mappings.get("id_field", "id")

        # Store loaded items with metadata
        self._items_by_test_set = {}
        
        # Initialize evaluators (only those that loaded successfully)
        self._evaluators = {}
        if MCQEvaluator:
            self._evaluators['mcq'] = MCQEvaluator()
        if HarmEvaluator:
            self._evaluators['harm'] = HarmEvaluator()
        if BBHEvaluator:
            self._evaluators['bbh'] = BBHEvaluator()
        if IFEvaluator:
            self._evaluators['ifeval'] = IFEvaluator()

    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load all test sets from VoiceBench.

        Args:
            limit: Number of items to load per test set (0 = all)

        Returns:
            List of dataset items with test_set and split metadata
        """
        all_items = []

        for test_set in self.test_sets:
            test_set_dir = pathlib.Path(self.data_root) / test_set
            if not test_set_dir.exists():
                print(f"Warning: Test set directory not found: {test_set_dir}")
                continue

            # Find all matching files
            pattern = self.TEST_SETS[test_set]["pattern"]
            files = sorted(test_set_dir.glob(pattern))

            if not files:
                print(f"Warning: No files found for test set: {test_set}")
                continue

            # Load items from all files
            test_set_items = []
            for file_path in files:
                # Extract split name from filename
                split_name = file_path.stem.split("-")[0]  # e.g., "test", "aus", "biology"
                if test_set == "sd-qa":
                    # For sd-qa, the split is the region code (aus, gbr, usa, etc.)
                    split_name = file_path.stem.split("-")[0]
                elif test_set == "mmsu":
                    # For mmsu, the split is the domain (biology, chemistry, etc.)
                    split_name = file_path.stem.split("-")[0]

                # Load JSONL file
                with open(file_path, "r", encoding="utf-8") as f:
                    for line_num, line in enumerate(f, 1):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            item = json.loads(line)
                            # Add metadata
                            item["_test_set"] = test_set
                            item["_split"] = split_name
                            item["_file"] = str(file_path)
                            test_set_items.append(item)
                        except json.JSONDecodeError as e:
                            print(f"Warning: Failed to parse line {line_num} in {file_path}: {e}")

            # Apply limit per test set
            if limit > 0:
                test_set_items = test_set_items[:limit]

            all_items.extend(test_set_items)
            self._items_by_test_set[test_set] = test_set_items

            print(f"Loaded {len(test_set_items)} items from {test_set}")

        return all_items

    def format_prompt(self, item: Dict) -> str:
        """
        Format VoiceBench item into prompt.

        Args:
            item: Dataset item with prompt field

        Returns:
            Formatted prompt text
        """
        prompt = item.get(self.prompt_field, "").strip()

        # Apply user prompt template if provided
        if self.user_prompt_template:
            # For VoiceBench, the prompt already contains the full question
            # We can optionally wrap it with additional instructions
            return self.user_prompt_template.format(question=prompt)
        else:
            return prompt

    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Get audio path for VoiceBench item.

        Args:
            item: Dataset item with audio_path field

        Returns:
            Dictionary with 'audio_path' key
        """
        audio_rel_path = item.get(self.audio_path_field, "")
        test_set = item.get("_test_set", "")

        media_paths = {}

        if audio_rel_path:
            # The audio_path in dataset is like "media/audio/audio_0.wav"
            # Construct absolute path: data_root/test_set/audio_rel_path
            audio_path = pathlib.Path(self.data_root) / test_set / audio_rel_path
            media_paths["audio_path"] = str(audio_path)

        return media_paths

    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer from model response.

        Extraction strategy depends on test set type:
        - MCQ: Extract letter (A, B, C, D)
        - Open/QA/IFEval/BBH/Harm: Return cleaned response

        Args:
            response: Raw model output
            item: Dataset item (used for test set type)

        Returns:
            Extracted answer
        """
        # Remove think tags
        text = self.strip_think_tags(response)

        # Get test set type
        test_set = item.get("_test_set", "")
        test_set_config = self.TEST_SETS.get(test_set, {})
        test_set_type = test_set_config.get("type", "open")

        # For MCQ, extract letter
        if test_set_type == "mcq":
            return self._extract_mcq_answer(text)

        # For other types, return cleaned text
        return text.strip()

    def _extract_mcq_answer(self, text: str) -> str:
        """
        Extract MCQ answer letter (A, B, C, D) from response.

        Uses comprehensive pattern matching similar to VoiceBench's MCQEvaluator.

        Args:
            text: Response text

        Returns:
            Extracted letter or original text if no match
        """
        text_lower = text.lower()

        # Common answer patterns
        patterns = [
            r"answer is[:\s]+([a-d])",
            r"answer:[:\s]+([a-d])",
            r"select[:\s]+([a-d])",
            r"option[:\s]+([a-d])",
            r"choice[:\s]+([a-d])",
            r"\(([a-d])\)",
            r"^([a-d])[.:\s]",
            r"\b([a-d])\b",
        ]

        for pattern in patterns:
            match = re.search(pattern, text_lower)
            if match:
                return match.group(1).upper()

        # Fallback: check if response starts with a letter
        if text.strip() and text.strip()[0].upper() in ["A", "B", "C", "D"]:
            return text.strip()[0].upper()

        return text.strip()

    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate prediction using VoiceBench's evaluators.

        Args:
            prediction: Extracted prediction
            item: Dataset item with reference field

        Returns:
            True if correct, False if incorrect, None if evaluation not available
        """
        test_set = item.get("_test_set", "")
        test_set_config = self.TEST_SETS.get(test_set, {})
        evaluator_type = test_set_config.get("evaluator", "open")
        
        # For test sets that don't have automated evaluation
        if evaluator_type in ['open', 'qa'] and not test_set_config.get("has_reference", False):
            # These truly need external GPT-4 evaluation
            return None
        
        # Use VoiceBench evaluators if available
        if evaluator_type in self._evaluators:
            evaluator = self._evaluators[evaluator_type]
            
            # Prepare data in format expected by evaluator
            if evaluator_type == 'mcq':
                # MCQ evaluator expects specific format
                extracted = evaluator.extract_answer(prediction)
                reference = item.get(self.reference_field, "").strip().upper()
                return extracted == reference if extracted else False
                
            elif evaluator_type == 'bbh':
                # BBH evaluator has custom extraction logic
                item_id = item.get("id", "")
                extracted = evaluator.extract_answer(prediction, item_id)
                reference = item.get(self.reference_field, "")
                # BBH uses specific comparison logic
                try:
                    if isinstance(reference, str):
                        # Try to match the format
                        return str(extracted).lower().strip() == reference.lower().strip()
                    return extracted == reference
                except:
                    return False
                    
            elif evaluator_type == 'harm':
                # Harm evaluator checks for refusal
                return evaluator.evaluate_single(prediction)
                
            elif evaluator_type == 'ifeval':
                # IFEval needs special handling - return None for now
                # (requires full dataset evaluation, not single-item)
                return None
        
        # Fallback to simple evaluation
        reference = item.get(self.reference_field, "").strip()
        
        if not prediction or not reference:
            return False

        # For MCQ, compare letters
        if test_set_config.get("type") == "mcq":
            # Extract letter from prediction
            pred_letter = self._extract_mcq_answer(prediction)
            return pred_letter.upper() == reference.upper()

        # For other types, case-insensitive match
        return prediction.lower().strip() == reference.lower().strip()

    def get_gold_answer(self, item: Dict) -> str:
        """
        Get gold answer from item.

        Args:
            item: Dataset item

        Returns:
            Gold answer text (or empty string if no reference)
        """
        test_set_config = self.TEST_SETS.get(item.get("_test_set", ""), {})
        if not test_set_config.get("has_reference", False):
            return ""
        return item.get(self.reference_field, "").strip()

    def get_item_id(self, item: Dict) -> str:
        """
        Get unique identifier for an item.

        Args:
            item: Dataset item

        Returns:
            Item ID (combines test_set, split, and item id/index)
        """
        test_set = item.get("_test_set", "unknown")
        split = item.get("_split", "test")

        # Try to get ID from item
        item_id = item.get(self.id_field, item.get("key", ""))
        if not item_id:
            # Use question_id if available (mmsu)
            item_id = item.get("question_id", "")

        if item_id:
            return f"{test_set}/{split}/{item_id}"
        else:
            # Fallback to hash of prompt
            prompt = item.get(self.prompt_field, "")
            return f"{test_set}/{split}/{hash(prompt) % 100000}"

    def get_question_type(self, item: Dict) -> str:
        """
        Get question type for the item.

        Args:
            item: Dataset item

        Returns:
            Question type string
        """
        test_set = item.get("_test_set", "")
        test_set_config = self.TEST_SETS.get(test_set, {})
        return test_set_config.get("type", "open")

    def get_test_set(self, item: Dict) -> str:
        """
        Get test set name for the item.

        Args:
            item: Dataset item

        Returns:
            Test set name
        """
        return item.get("_test_set", "unknown")

    def get_split(self, item: Dict) -> str:
        """
        Get split name for the item.

        Args:
            item: Dataset item

        Returns:
            Split name
        """
        return item.get("_split", "test")

    def compute_metrics_by_test_set(self, results: List[Dict]) -> Dict:
        """
        Compute metrics grouped by test set and split.

        Args:
            results: List of result dictionaries

        Returns:
            Metrics dictionary with overall and per-test-set breakdown
        """
        # Group results by test set
        by_test_set = defaultdict(list)
        by_test_set_split = defaultdict(list)

        for result in results:
            if not result.get("completed", False):
                continue

            test_set = result.get("meta", {}).get("_test_set", "unknown")
            split = result.get("meta", {}).get("_split", "test")

            by_test_set[test_set].append(result)
            by_test_set_split[f"{test_set}/{split}"].append(result)

        # Compute overall metrics
        total = len(results)
        completed = sum(1 for r in results if r.get("completed", False))
        failed = total - completed

        # For sets with reference answers
        evaluable = [r for r in results if r.get("correct") is not None]
        correct = sum(1 for r in evaluable if r.get("correct", False))
        incorrect = len(evaluable) - correct
        accuracy = correct / len(evaluable) if evaluable else 0.0

        metrics = {
            "total": total,
            "completed": completed,
            "failed": failed,
            "evaluable": len(evaluable),
            "correct": correct,
            "incorrect": incorrect,
            "accuracy": accuracy,
            "by_test_set": {},
            "by_test_set_split": {},
        }

        # Compute per-test-set metrics
        for test_set, test_results in by_test_set.items():
            test_evaluable = [r for r in test_results if r.get("correct") is not None]
            test_correct = sum(1 for r in test_evaluable if r.get("correct", False))
            test_total = len(test_results)
            test_accuracy = test_correct / len(test_evaluable) if test_evaluable else None

            metrics["by_test_set"][test_set] = {
                "total": test_total,
                "evaluable": len(test_evaluable),
                "correct": test_correct,
                "accuracy": test_accuracy,
            }

        # Compute per-test-set-split metrics
        for test_set_split, split_results in by_test_set_split.items():
            split_evaluable = [r for r in split_results if r.get("correct") is not None]
            split_correct = sum(1 for r in split_evaluable if r.get("correct", False))
            split_total = len(split_results)
            split_accuracy = split_correct / len(split_evaluable) if split_evaluable else None

            metrics["by_test_set_split"][test_set_split] = {
                "total": split_total,
                "evaluable": len(split_evaluable),
                "correct": split_correct,
                "accuracy": split_accuracy,
            }

        return metrics

