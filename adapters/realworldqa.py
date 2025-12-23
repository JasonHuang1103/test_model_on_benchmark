#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RealWorldQA adapter.

RealWorldQA is a visual reasoning benchmark that tests models on real-world scenarios
through images. Questions can be either multiple choice or open-ended.

Dataset format:
- question: Question text (may include embedded choices like "A. choice1\nB. choice2")
- answer: Answer (either a letter A/B/C/D for MCQ, or text/number for open-ended)
- image_path: Relative path to image file (e.g., "media/image/0.webp")

The adapter supports:
- Image-only input
- Mixed question types (MCQ and open-ended)
- Parsing embedded choices from question text
- Exact text matching for evaluation
"""

import pathlib
import re
from typing import Dict, List, Optional, Tuple

from .base import BaseAdapter


class RealWorldQAAdapter(BaseAdapter):
    """Adapter for RealWorldQA visual reasoning benchmark."""

    def __init__(self, config: Dict):
        """
        Initialize RealWorldQA adapter.

        Expected config keys:
        - dataset_path: Path to test.jsonl
        - data_root: Root directory for image files
        - prompt_template: Dict with 'system' and 'user' keys
        - field_mappings: Field names for question, answer, image_path
        """
        super().__init__(config)

        # Extract field mappings with defaults
        self.question_field = self.field_mappings.get("question_field", "question")
        self.answer_field = self.field_mappings.get("answer_field", "answer")
        self.image_path_field = self.field_mappings.get(
            "image_path_field", "image_path"
        )

    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load RealWorldQA dataset from JSONL file.

        Args:
            limit: Number of items to load (0 = all)

        Returns:
            List of dataset items
        """
        items = self.load_json_or_jsonl(self.dataset_path)
        if limit > 0:
            items = items[:limit]
        return items

    def is_mcq_answer(self, answer: str) -> bool:
        """
        Determine if the answer is a multiple choice letter (A/B/C/D).

        Args:
            answer: Answer string

        Returns:
            True if answer is a single letter A-D
        """
        return len(answer) == 1 and answer.upper() in ["A", "B", "C", "D"]

    def format_prompt(self, item: Dict) -> str:
        """
        Format RealWorldQA item into prompt.

        Since questions already include all formatting and instructions,
        we just pass them through as-is.

        Args:
            item: Dataset item with question field

        Returns:
            Formatted prompt text (just the question itself)
        """
        question = item.get(self.question_field, "").strip()
        # Question already contains all instructions and formatting
        return question

    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Get image path for RealWorldQA item.

        Args:
            item: Dataset item with image_path field

        Returns:
            Dictionary with 'image_path' key
        """
        image_rel_path = item.get(self.image_path_field, "")

        media_paths = {}

        if image_rel_path:
            # The image_path in dataset is like "media/image/0.webp"
            # Construct full path relative to benchmark directory
            image_path = pathlib.Path(self.data_root) / image_rel_path
            media_paths["image_path"] = str(image_path)

        return media_paths

    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer from model response.

        For RealWorldQA, answers can be:
        - Single letter (A/B/C/D) for multiple choice
        - Word or number for open-ended questions

        Args:
            response: Raw model output
            item: Dataset item (used for context)

        Returns:
            Extracted answer
        """
        # Remove think tags
        text = self.strip_think_tags(response).strip()

        # Determine if gold answer is MCQ by checking if it's a single letter
        gold_answer = self.get_gold_answer(item)
        is_mcq = self.is_mcq_answer(gold_answer)

        if is_mcq:
            # Multiple choice - try to extract letter (A/B/C/D)
            # Look for standalone letter
            match = re.search(r"\b([A-D])\b", text, re.IGNORECASE)
            if match:
                return match.group(1).upper()

            # Check first character
            if text and text[0].upper() in ["A", "B", "C", "D"]:
                return text[0].upper()

        # Open-ended question or fallback - return cleaned text
        # Remove common prefixes
        text = re.sub(
            r"^(the answer is|answer:|it is|yes,?|no,?)\s*",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()

        # For single word/number answers, take first word
        words = text.split()
        if words:
            return words[0]

        return text

    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate prediction against gold answer.

        Uses case-insensitive exact matching for both MCQ and open-ended questions.

        Args:
            prediction: Extracted prediction
            item: Dataset item with answer field

        Returns:
            True if prediction matches gold answer
        """
        gold_answer = self.get_gold_answer(item)

        if not prediction or not gold_answer:
            return False

        # Case-insensitive exact match
        pred_lower = prediction.strip().lower()
        gold_lower = gold_answer.strip().lower()

        # Direct match
        if pred_lower == gold_lower:
            return True

        # For numbers, try numeric comparison
        try:
            pred_num = float(prediction.strip())
            gold_num = float(gold_answer.strip())
            return abs(pred_num - gold_num) < 0.01
        except (ValueError, AttributeError):
            pass

        return False

    def get_gold_answer(self, item: Dict) -> str:
        """
        Get gold answer from item.

        Args:
            item: Dataset item

        Returns:
            Gold answer text or letter
        """
        return item.get(self.answer_field, "").strip()

    def get_item_id(self, item: Dict) -> str:
        """
        Get unique identifier for an item.

        Since RealWorldQA doesn't have explicit IDs, use image path.

        Args:
            item: Dataset item

        Returns:
            Item ID (based on image path)
        """
        image_path = item.get(self.image_path_field, "unknown")
        # Extract number from path like "media/image/0.webp"
        match = re.search(r"/(\d+)\.", image_path)
        if match:
            return match.group(1)
        return pathlib.Path(image_path).stem

    def is_multiple_choice(self, item: Dict) -> bool:
        """
        Determine if question is multiple choice by checking the answer format.

        Args:
            item: Dataset item

        Returns:
            True if answer is a single letter (A/B/C/D)
        """
        gold_answer = self.get_gold_answer(item)
        return self.is_mcq_answer(gold_answer)

    def get_choices(self, item: Dict) -> Optional[List[str]]:
        """
        Get choices for the item.

        For RealWorldQA, choices are embedded in the question text itself,
        so we return None to indicate they're not separately available.

        Args:
            item: Dataset item

        Returns:
            None (choices are embedded in question)
        """
        return None
