#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MMAU adapter.

MMAU (Massive Multi-Task Audio Understanding and Reasoning) is a benchmark
designed to evaluate multimodal audio understanding models on tasks requiring
expert-level knowledge and complex reasoning across speech, environmental sounds,
and music.

Dataset format:
- id: Unique identifier (UUID)
- audio_id: Relative path to audio file (e.g., "./test-mini-audios/UUID.wav")
- question: Question text
- choices: List of answer choices (typically 4 options)
- answer: Full text of the correct answer (must match one choice exactly)
- dataset: Source dataset (e.g., "AudioSet")
- task: Audio task type (sound, music, speech)
- split: Dataset split (test-mini, test)
- category: Main category (e.g., "Reasoning", "Information Retrieval")
- sub-category: Detailed sub-category
- difficulty: Difficulty level (easy, medium, hard)

The adapter supports:
- Audio-only input (no image/video)
- Multiple choice questions with exact text matching
- Token-based evaluation (same as MMAR)
"""

import pathlib
import re
from typing import Dict, List

from .base import BaseAdapter


class MMAUAdapter(BaseAdapter):
    """Adapter for MMAU audio understanding benchmark."""

    def __init__(self, config: Dict):
        """
        Initialize MMAU adapter.

        Expected config keys:
        - dataset_path: Path to mmau-test-mini.json
        - data_root: Root directory for audio files
        - prompt_template: Dict with 'system' and 'user' keys
        - field_mappings: Field names for question, choices, answer, etc.
        """
        super().__init__(config)

        # Extract field mappings with defaults
        self.question_field = self.field_mappings.get("question_field", "question")
        self.choices_field = self.field_mappings.get("choices_field", "choices")
        self.answer_field = self.field_mappings.get("answer_field", "answer")
        self.audio_id_field = self.field_mappings.get("audio_id_field", "audio_id")
        self.id_field = self.field_mappings.get("id_field", "id")
        self.task_field = self.field_mappings.get("task_field", "task")
        self.difficulty_field = self.field_mappings.get(
            "difficulty_field", "difficulty"
        )
        self.category_field = self.field_mappings.get("category_field", "category")
        self.subcategory_field = self.field_mappings.get(
            "subcategory_field", "sub-category"
        )
        self.choices_separator = self.field_mappings.get("choices_separator", "\n")

    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load MMAU dataset from JSON file.

        Args:
            limit: Number of items to load (0 = all)

        Returns:
            List of dataset items
        """
        items = self.load_json_or_jsonl(self.dataset_path)
        if limit > 0:
            items = items[:limit]
        return items

    def format_choices_with_letters(self, choices: List[str]) -> str:
        """
        Format choices list with letters (A, B, C, D, ...).

        Args:
            choices: List of choice strings

        Returns:
            Formatted string like "A. choice1\nB. choice2\n..."
        """
        formatted_choices = []
        for i, choice in enumerate(choices):
            # Convert index to letter: 0->A, 1->B, ..., 25->Z
            letter = chr(65 + i) if i < 26 else f"{i+1}"
            formatted_choices.append(f"{letter}. {choice}")
        return self.choices_separator.join(formatted_choices)

    def format_prompt(self, item: Dict) -> str:
        """
        Format MMAU item into prompt.

        Args:
            item: Dataset item with question and choices fields

        Returns:
            Formatted prompt text
        """
        question = item.get(self.question_field, "").strip()
        choices = item.get(self.choices_field, [])

        # Format with A/B/C/D letters
        choices_text = self.format_choices_with_letters(choices)

        # Apply user prompt template
        prompt = self.user_prompt_template.format(
            question=question, choices=choices_text
        )

        return prompt

    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Get audio path for MMAU item.

        Args:
            item: Dataset item with audio_id field

        Returns:
            Dictionary with 'audio_path' key
        """
        audio_id = item.get(self.audio_id_field, "")

        media_paths = {}

        if audio_id:
            # The audio_id in dataset is like "./test-mini-audios/UUID.wav"
            # Extract just the filename (UUID.wav) and map to audios/ directory
            audio_filename = pathlib.Path(audio_id).name
            audio_path = pathlib.Path(self.data_root) / audio_filename
            media_paths["audio_path"] = str(audio_path)

        return media_paths

    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer from model response.

        For MMAU, we try to extract the full answer text rather than just the letter,
        since evaluation uses exact text matching.

        Args:
            response: Raw model output
            item: Dataset item (used for choice matching)

        Returns:
            Extracted answer text or letter
        """
        # Remove think tags
        text = self.strip_think_tags(response)

        # Get the list of choices
        choices = item.get(self.choices_field, [])
        num_choices = len(choices)

        # Build valid letter pattern based on number of choices
        valid_letters = [chr(65 + i) for i in range(min(num_choices, 26))]
        letter_pattern = "|".join(valid_letters)

        # Strategy 1: Try to find full choice text in response
        # This is preferred since MMAU uses exact text matching
        for choice in choices:
            # Check if the full choice text appears in response
            if choice.strip().lower() in text.lower():
                return choice.strip()

        # Strategy 2: Try to extract letter and convert to choice text
        # Look for standalone letter (e.g., "A", "B", "C")
        match = re.search(rf"\b({letter_pattern})\b", text, re.IGNORECASE)
        if match:
            letter = match.group(1).upper()
            letter_idx = ord(letter) - 65  # A->0, B->1, etc.
            if 0 <= letter_idx < len(choices):
                return choices[letter_idx].strip()

        # Strategy 3: Check if first character is a valid letter
        text_stripped = text.strip()
        if text_stripped and text_stripped[0].upper() in valid_letters:
            letter_idx = ord(text_stripped[0].upper()) - 65
            if 0 <= letter_idx < len(choices):
                return choices[letter_idx].strip()

        # Fallback: Return the raw response (will be handled by string_match)
        return text.strip()

    def tokenize(self, text: str) -> set:
        """
        Tokenize text for string matching.
        Convert to lowercase and extract word tokens.

        Args:
            text: Input text

        Returns:
            Set of word tokens
        """
        return set(re.findall(r"\b\w+\b", text.lower()))

    def string_match(self, answer: str, prediction: str, choices: List[str]) -> bool:
        """
        String matching function following MMAU's evaluation logic.

        This implements the exact matching strategy from MMAU's evaluation.py:
        - Condition 1: All tokens of the answer are in the prediction
        - Condition 2: Prediction does not contain any tokens from incorrect choices

        Args:
            answer: Ground truth answer text
            prediction: Model prediction text
            choices: List of all choices

        Returns:
            True if prediction matches answer
        """
        # Tokenize prediction and answer
        prediction_tokens = self.tokenize(prediction)
        answer_tokens = self.tokenize(answer)

        if not prediction_tokens:
            return False

        # Tokenize incorrect choices and exclude tokens present in the answer
        incorrect_tokens = set()
        for choice in choices:
            choice_tokens = self.tokenize(choice)
            if choice_tokens != answer_tokens:
                incorrect_tokens.update(choice_tokens - answer_tokens)

        # Condition 1: All tokens of the answer are in the prediction
        cond1 = answer_tokens.issubset(prediction_tokens)

        # Condition 2: Prediction does not contain any tokens from incorrect choices
        cond2 = prediction_tokens.isdisjoint(incorrect_tokens)

        return cond1 and cond2

    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate prediction against gold answer using MMAU's string matching.

        Args:
            prediction: Extracted prediction text
            item: Dataset item with answer and choices fields

        Returns:
            True if prediction matches gold answer
        """
        # Get gold answer and choices
        gold_answer = self.get_gold_answer(item)
        choices = item.get(self.choices_field, [])

        if not prediction or not gold_answer:
            return False

        # Use MMAU's string matching evaluation
        return self.string_match(gold_answer, prediction, choices)

    def get_gold_answer(self, item: Dict) -> str:
        """
        Get gold answer from item.

        Args:
            item: Dataset item

        Returns:
            Gold answer text (full answer, not letter)
        """
        return item.get(self.answer_field, "").strip()

    def get_item_id(self, item: Dict) -> str:
        """
        Get unique identifier for an item.

        Args:
            item: Dataset item

        Returns:
            Item ID (UUID)
        """
        return str(item.get(self.id_field, "unknown"))

    def get_choices(self, item: Dict) -> List[str]:
        """
        Get list of choices for an item.

        Args:
            item: Dataset item

        Returns:
            List of choice strings
        """
        return item.get(self.choices_field, [])

    def get_task(self, item: Dict) -> str:
        """
        Get task type for an item.

        Args:
            item: Dataset item

        Returns:
            Task string (sound, music, or speech)
        """
        return item.get(self.task_field, "")

    def get_difficulty(self, item: Dict) -> str:
        """
        Get difficulty level for an item.

        Args:
            item: Dataset item

        Returns:
            Difficulty string (easy, medium, or hard)
        """
        return item.get(self.difficulty_field, "")

    def get_category(self, item: Dict) -> str:
        """
        Get main category for an item.

        Args:
            item: Dataset item

        Returns:
            Category string (e.g., "Reasoning", "Information Retrieval")
        """
        return item.get(self.category_field, "")

    def get_subcategory(self, item: Dict) -> str:
        """
        Get sub-category for an item.

        Args:
            item: Dataset item

        Returns:
            Sub-category string
        """
        return item.get(self.subcategory_field, "")
