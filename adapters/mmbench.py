#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MMBench adapter.

MMBench is a comprehensive multimodal benchmark for evaluating vision-language models.
It covers various visual reasoning tasks with multiple-choice questions.

Dataset format:
- index: Item index
- question: Question text
- hint: Additional context/hint (often contains experiment descriptions)
- A, B, C, D: Option texts (some may be null)
- category: Task category
- source: Source dataset
- l2-category: L2 category
- answer: Ground truth answer (may be empty for test set)
- image_path: Relative path to image file (e.g., "image/xxx.png")
"""

import pathlib
import re
from typing import Dict, List, Optional

from .base import BaseAdapter


class MMBenchAdapter(BaseAdapter):
    """Adapter for MMBench multimodal benchmark."""

    def __init__(self, config: Dict):
        """
        Initialize MMBench adapter.

        Expected config keys:
        - dataset_path: Path to test.jsonl file
        - data_root: Root directory containing image files
        - prompt_template: Dict with 'system' and 'user' keys
        - field_mappings: Field names for question, answer, image_path, etc.
        """
        super().__init__(config)

        # Extract field mappings with defaults
        self.question_field = self.field_mappings.get("question_field", "question")
        self.hint_field = self.field_mappings.get("hint_field", "hint")
        self.answer_field = self.field_mappings.get("answer_field", "answer")
        self.image_path_field = self.field_mappings.get("image_path_field", "image_path")
        self.id_field = self.field_mappings.get("id_field", "index")
        self.option_fields = self.field_mappings.get("option_fields", ["A", "B", "C", "D"])

    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load MMBench dataset from JSONL file.

        Args:
            limit: Number of items to load (0 = all)

        Returns:
            List of dataset items
        """
        items = self.load_json_or_jsonl(self.dataset_path)
        if limit > 0:
            items = items[:limit]
        return items

    def get_options(self, item: Dict) -> List[tuple]:
        """
        Extract valid options from item (A, B, C, D), filtering out nulls.

        Args:
            item: Dataset item with option fields

        Returns:
            List of tuples: [(letter, option_text), ...]
        """
        options = []
        for letter in self.option_fields:
            option_text = item.get(letter)
            # Filter out null/None/empty options
            if option_text is not None and str(option_text).strip():
                options.append((letter, str(option_text).strip()))
        return options

    def format_prompt(self, item: Dict) -> str:
        """
        Format MMBench item into prompt with all options.

        Args:
            item: Dataset item with question, hint, and options

        Returns:
            Formatted prompt text
        """
        question = item.get(self.question_field, "").strip()
        hint = item.get(self.hint_field, "").strip()
        
        # Get valid options
        options = self.get_options(item)
        
        # Build choices text
        choices_lines = []
        for letter, option_text in options:
            choices_lines.append(f"{letter}. {option_text}")
        choices_text = "\n".join(choices_lines)
        
        # Combine hint and question if hint exists
        if hint:
            question_text = f"{hint}\n\n{question}"
        else:
            question_text = question
        
        # Get valid choice letters
        choice_letters = ", ".join([opt[0] for opt in options])
        
        # Format with user template if available
        if self.user_prompt_template:
            prompt = self.user_prompt_template.format(
                question=question_text,
                choices=choices_text,
                choice_letters=choice_letters
            )
        else:
            # Default formatting
            prompt = f"{question_text}\n\nChoices:\n{choices_text}\n\nAnswer with exactly one of: {choice_letters}."
        
        return prompt

    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Get image path for MMBench item.

        Args:
            item: Dataset item with image_path field

        Returns:
            Dictionary with 'image_path' key
        """
        image_rel_path = item.get(self.image_path_field, "")

        media_paths = {}

        if image_rel_path:
            # image_path is relative like "image/xxx.png"
            # Construct absolute path from data_root
            image_path = pathlib.Path(self.data_root) / image_rel_path
            media_paths["image_path"] = str(image_path)

        return media_paths

    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer from model response.

        For MMBench, we expect a single letter (A, B, C, or D).

        Args:
            response: Raw model output
            item: Dataset item (for context)

        Returns:
            Extracted answer letter (A, B, C, or D)
        """
        # Remove think tags
        text = self.strip_think_tags(response).strip()

        # Get valid option letters for this item
        options = self.get_options(item)
        valid_letters = [opt[0] for opt in options]

        # Try multiple patterns to extract the answer letter
        patterns = [
            # Standalone letter in parentheses or brackets: (A), [A], etc.
            r"[\[\(]?\b([A-D])\b[\]\)]?",
            # Letter after common prefixes
            r"(?:answer|choice|option|correct answer|the answer is|answer:)\s*[:\-]?\s*([A-D])",
            # Letter at the start of response
            r"^\s*([A-D])\s*[\.\)]?\s*",
            # Letter at the end of response
            r"([A-D])\s*[\.\)]?\s*$",
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                letter = match.group(1).upper()
                if letter in valid_letters:
                    return letter

        # Fallback: check first character
        if text and text[0].upper() in valid_letters:
            return text[0].upper()

        # Fallback: check if any valid letter appears in the text
        text_upper = text.upper()
        for letter in valid_letters:
            if f" {letter} " in text_upper or text_upper.startswith(f"{letter}") or text_upper.endswith(f"{letter}"):
                return letter

        # If no clear match, return empty string (don't guess)
        return ""

    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate prediction against gold answer.

        Uses case-insensitive exact matching for the answer letter.

        Args:
            prediction: Extracted prediction (should be A, B, C, or D)
            item: Dataset item with answer field

        Returns:
            True if prediction matches gold answer
        """
        gold_answer = self.get_gold_answer(item)

        if not prediction or not gold_answer:
            return False

        # Case-insensitive exact match
        pred_upper = prediction.strip().upper()
        gold_upper = gold_answer.strip().upper()

        return pred_upper == gold_upper

    def get_gold_answer(self, item: Dict) -> str:
        """
        Get gold answer from item.

        Args:
            item: Dataset item

        Returns:
            Gold answer letter (A, B, C, or D) or empty string
        """
        answer = item.get(self.answer_field, "").strip()
        return answer

    def get_item_id(self, item: Dict) -> str:
        """
        Get unique identifier for an item.

        Args:
            item: Dataset item

        Returns:
            Item ID (index field)
        """
        index = item.get(self.id_field)
        if index is not None:
            return str(index)
        return "unknown"

    def get_choices(self, item: Dict) -> Optional[List[str]]:
        """
        Get list of choices for the item.

        Args:
            item: Dataset item

        Returns:
            List of choice strings
        """
        options = self.get_options(item)
        return [opt[1] for opt in options]  # Return just the option texts

    def is_multiple_choice(self, item: Dict) -> bool:
        """
        Check if item is multiple choice.

        MMBench items are always multiple choice.

        Args:
            item: Dataset item

        Returns:
            True (always multiple choice)
        """
        return True

