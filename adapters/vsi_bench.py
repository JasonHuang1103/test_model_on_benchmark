#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VSI-Bench adapter.

VSI-Bench (Video Spatial Intelligence Benchmark) is a video understanding benchmark
that evaluates spatial reasoning and scene understanding across multiple datasets.

Dataset structure:
- test.jsonl with fields:
  - id: Item identifier
  - dataset: Source dataset (arkitscenes, scannet, scannetpp)
  - scene_name: Scene identifier (used for video filename)
  - question_type: Type of question (e.g., object_counting)
  - question: Question text
  - ground_truth: Answer (free-form text, typically numbers for counting tasks)
  - options: null (free response, no multiple choice)

- Videos stored at: ./benchmarks/VSI-Bench/data/{dataset}/{scene_name}.mp4

The benchmark uses free-form responses (not multiple choice), so answers are
evaluated using flexible text matching and numeric comparison where applicable.
"""

import pathlib
import re
from typing import Dict, List, Optional

from .base import BaseAdapter


class VSIBenchAdapter(BaseAdapter):
    """
    Adapter for VSI-Bench video spatial intelligence benchmark.

    Handles free-form question answering with video input.
    Primarily focuses on spatial reasoning tasks like object counting.
    """

    def __init__(self, config: Dict):
        """
        Initialize VSI-Bench adapter.

        Args:
            config: Configuration dictionary with dataset settings
        """
        super().__init__(config)

        # Field mappings
        self.id_field = self.field_mappings.get("id_field", "id")
        self.dataset_field = self.field_mappings.get("dataset_field", "dataset")
        self.scene_name_field = self.field_mappings.get("scene_name_field", "scene_name")
        self.question_type_field = self.field_mappings.get(
            "question_type_field", "question_type"
        )
        self.question_field = self.field_mappings.get("question_field", "question")
        self.ground_truth_field = self.field_mappings.get(
            "ground_truth_field", "ground_truth"
        )

    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load VSI-Bench dataset from JSONL file.

        Args:
            limit: Maximum number of items to load (0 = all)

        Returns:
            List of dataset items
        """
        items = self.load_json_or_jsonl(self.dataset_path)
        if limit > 0:
            items = items[:limit]
        return items

    def format_prompt(self, item: Dict) -> str:
        """
        Format VSI-Bench item into prompt with video.

        VSI-Bench questions are self-contained - they already include
        all necessary instructions, choices (if MCQ), and format specifications.
        We simply pass the question through as-is.

        Args:
            item: Dataset item with question field

        Returns:
            Formatted prompt text (just the question)
        """
        question = item.get(self.question_field, "").strip()

        # Use the user prompt template if provided, otherwise just use the question
        if self.user_prompt_template:
            prompt = self.user_prompt_template.format(question=question)
        else:
            prompt = question

        return prompt.strip()

    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Get video path for VSI-Bench item.

        Videos are stored at: data/{dataset}/{scene_name}.mp4

        Args:
            item: Dataset item with dataset and scene_name fields

        Returns:
            Dict with video_path
        """
        media_paths = {}

        dataset = item.get(self.dataset_field, "")
        scene_name = item.get(self.scene_name_field, "")

        if dataset and scene_name:
            # Construct video path: data/{dataset}/{scene_name}.mp4
            video_path = (
                pathlib.Path(self.data_root) / "data" / dataset / f"{scene_name}.mp4"
            )
            media_paths["video_path"] = str(video_path)

        return media_paths

    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer from model response.

        VSI-Bench has both MCQ and free-form questions:
        - For MCQ: Extract letter (A/B/C/D)
        - For free-form: Extract number or text phrase

        Args:
            response: Raw model output
            item: Dataset item (for context)

        Returns:
            Extracted answer
        """
        # Remove think tags
        text = self.strip_think_tags(response).strip()

        # Check if this is multiple choice
        options = item.get("options")
        if options and isinstance(options, list) and len(options) > 0:
            # Multiple choice - extract letter
            num_choices = len(options)
            valid_letters = [chr(65 + i) for i in range(num_choices)]  # A, B, C, D...
            letter_pattern = "|".join(valid_letters)

            # Look for standalone letter
            match = re.search(rf"\b({letter_pattern})\b", text, re.IGNORECASE)
            if match:
                return match.group(1).upper()

            # Check first character
            if text and text[0].upper() in valid_letters:
                return text[0].upper()

            # Try to match option text
            for i, option in enumerate(options):
                # Remove letter prefix from option (e.g., "A. text" -> "text")
                option_text = re.sub(r"^[A-Z]\.\s*", "", option).strip()
                if option_text.lower() in text.lower():
                    return chr(65 + i)

            # Fallback: return first letter-like character
            for char in text:
                if char.upper() in valid_letters:
                    return char.upper()

            return text[:1].upper() if text else ""

        # Free-form question - extract number or text
        ground_truth = self.get_gold_answer(item)
        is_numeric = self._is_numeric(ground_truth)

        if is_numeric:
            # Try to extract a number from the response
            # Look for standalone numbers first
            numbers = re.findall(r"\b\d+\.?\d*\b", text)
            if numbers:
                return numbers[0]

        # Remove common prefixes and get first meaningful content
        text = re.sub(
            r"^(the answer is|answer:|it is|there are|there is|i see|i count)\s*",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()

        # Get first sentence or phrase (up to period, newline, or comma)
        first_sentence = re.split(r"[.\n,]", text)[0].strip()

        # If numeric question, try to find number in first sentence
        if is_numeric:
            numbers = re.findall(r"\b\d+\.?\d*\b", first_sentence)
            if numbers:
                return numbers[0]

        # For non-numeric or fallback, return first word or short phrase
        words = first_sentence.split()
        if words:
            # Return first 1-3 words
            return " ".join(words[:3])

        return first_sentence if first_sentence else text

    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate prediction against ground truth.

        Uses flexible matching:
        - Numeric comparison for number answers
        - Case-insensitive exact match for text
        - Partial match for longer text answers

        Args:
            prediction: Extracted prediction
            item: Dataset item with ground_truth field

        Returns:
            True if prediction matches ground truth
        """
        ground_truth = self.get_gold_answer(item)

        if not prediction or not ground_truth:
            return False

        pred_clean = prediction.strip().lower()
        truth_clean = ground_truth.strip().lower()

        # Direct match
        if pred_clean == truth_clean:
            return True

        # Numeric comparison
        if self._is_numeric(ground_truth):
            try:
                pred_num = float(prediction.strip())
                truth_num = float(ground_truth.strip())
                # Allow small tolerance for floating point
                return abs(pred_num - truth_num) < 0.01
            except (ValueError, AttributeError):
                pass

        # Check if prediction contains the ground truth (or vice versa)
        # Useful for cases where model gives more verbose answer
        if truth_clean in pred_clean or pred_clean in truth_clean:
            return True

        return False

    def get_gold_answer(self, item: Dict) -> str:
        """
        Get ground truth answer from item.

        Args:
            item: Dataset item

        Returns:
            Ground truth answer string
        """
        return str(item.get(self.ground_truth_field, "")).strip()

    def get_item_id(self, item: Dict) -> str:
        """
        Get unique identifier for item.

        Args:
            item: Dataset item

        Returns:
            Item ID
        """
        return str(item.get(self.id_field, "unknown"))

    def get_question_type(self, item: Dict) -> str:
        """
        Get the type of question.

        Args:
            item: Dataset item

        Returns:
            Question type (e.g., "object_counting")
        """
        return item.get(self.question_type_field, "unknown")

    def get_dataset_name(self, item: Dict) -> str:
        """
        Get the source dataset name.

        Args:
            item: Dataset item

        Returns:
            Dataset name (e.g., "arkitscenes", "scannet", "scannetpp")
        """
        return item.get(self.dataset_field, "unknown")

    def is_multiple_choice(self, item: Dict) -> bool:
        """
        Check if item is multiple choice.

        VSI-Bench has both MCQ and free-form questions.

        Args:
            item: Dataset item

        Returns:
            True if item has options, False otherwise
        """
        options = item.get("options")
        return options is not None and isinstance(options, list) and len(options) > 0

    def get_choices(self, item: Dict) -> Optional[List[str]]:
        """
        Get list of choices for the item.

        Args:
            item: Dataset item

        Returns:
            List of choices if available, None otherwise
        """
        options = item.get("options")
        if options and isinstance(options, list) and len(options) > 0:
            return options
        return None

    @staticmethod
    def _is_numeric(value: str) -> bool:
        """
        Check if a string represents a numeric value.

        Args:
            value: String to check

        Returns:
            True if value is numeric
        """
        try:
            float(value.strip())
            return True
        except (ValueError, AttributeError):
            return False

