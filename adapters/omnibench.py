#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OmniBench adapter.

OmniBench is an omni-modal benchmark that evaluates models' ability to recognize,
interpret, and reason across visual, acoustic, and textual inputs simultaneously.

Dataset format:
- question: Question text
- options: String representation of a list of answer choices (typically 2-4 options)
- answer: Full text of the correct answer (must match one option)
- audio_path: Relative path to audio file from data_root (e.g., "media/audio/xxx.mp3")
- image_path: Relative path to image file from data_root (e.g., "media/image/xxx.png")
- index: Integer question ID
- task type: One of 7 task types
- audio type: One of 3 audio types (speech, sound event, music)
- audio content: Human-annotated audio transcripts (text alternative)
- image content: VLM-generated image caption (text alternative)

The adapter supports:
- Variable number of options (not limited to 4)
- Flexible answer extraction (letter-based or text-based matching)
- Robust evaluation with multiple fallback strategies
"""

import ast
import pathlib
import re
from typing import Dict, List, Optional

from .base import BaseAdapter


class OmniBenchAdapter(BaseAdapter):
    """Adapter for OmniBench omni-modal MCQ benchmark."""

    def __init__(self, config: Dict):
        """
        Initialize OmniBench adapter.

        Expected config keys:
        - dataset_path: Path to omnibench_dataset.jsonl
        - data_root: Root directory containing mm_data/audio and mm_data/image
        - prompt_template: Dict with 'system' and 'user' keys
        - field_mappings: Field names for question, options, answer, etc.
        """
        super().__init__(config)

        # Extract field mappings with defaults
        self.question_field = self.field_mappings.get("question_field", "question")
        self.options_field = self.field_mappings.get("options_field", "options")
        self.answer_field = self.field_mappings.get("answer_field", "answer")
        self.audio_path_field = self.field_mappings.get(
            "audio_path_field", "audio_path"
        )
        self.image_path_field = self.field_mappings.get(
            "image_path_field", "image_path"
        )
        self.index_field = self.field_mappings.get("index_field", "index")
        self.task_type_field = self.field_mappings.get("task_type_field", "task type")
        self.audio_type_field = self.field_mappings.get(
            "audio_type_field", "audio type"
        )
        self.choices_separator = self.field_mappings.get("choices_separator", "\n")

    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load OmniBench dataset from JSONL file.

        Args:
            limit: Number of items to load (0 = all)

        Returns:
            List of dataset items
        """
        items = self.load_json_or_jsonl(self.dataset_path)
        if limit > 0:
            items = items[:limit]
        return items

    def parse_options(self, options_str: str) -> List[str]:
        """
        Parse options string into a list of choice strings.

        The options field in OmniBench is a string representation of a list
        with newline-separated items, formatted like:
        "['option1'\n 'option2'\n 'option3'\n 'option4']"

        In Python, adjacent string literals are concatenated, so we need to
        add commas between them before parsing.

        Args:
            options_str: String representation of options list

        Returns:
            List of option strings
        """
        # Handle the special format: convert "['a'\n 'b']" to "['a', 'b']"
        # Replace patterns like: '\n ' with ', ' when inside the list brackets
        fixed_str = options_str

        # Replace newlines between quoted strings with commas
        # Handles all combinations: '...' \n '...', "..." \n "...", '...' \n "...", "..." \n '...'
        fixed_str = re.sub(r'(["\'])\s*\n\s+(["\'])', r"\1, \2", fixed_str)

        try:
            # Try ast.literal_eval with the fixed string
            options_list = ast.literal_eval(fixed_str)
            if isinstance(options_list, list):
                return [str(opt).strip() for opt in options_list]
        except (ValueError, SyntaxError):
            # If parsing still fails, handle manually
            pass

        # Fallback: manual parsing
        # Split by newlines first
        options = []
        for line in options_str.split("\n"):
            line = line.strip()

            # Remove leading/trailing brackets and spaces
            if line.startswith("["):
                line = line[1:].strip()
            if line.endswith("]"):
                line = line[:-1].strip()

            # Remove quotes from start and end
            if line.startswith("'") and line.endswith("'"):
                line = line[1:-1]
            elif line.startswith('"') and line.endswith('"'):
                line = line[1:-1]

            if line:
                options.append(line)

        if options:
            return options

        # Last resort: return as single item
        return [options_str]

    def format_choices_with_letters(self, options: List[str]) -> str:
        """
        Format options list with letters (A, B, C, D, E, ...).

        Args:
            options: List of option strings (supports any number of options)

        Returns:
            Formatted string like "A. option1\nB. option2\n..."
        """
        formatted_choices = []
        for i, option in enumerate(options):
            # Convert index to letter: 0->A, 1->B, ..., 25->Z
            letter = chr(65 + i) if i < 26 else f"{i+1}"
            formatted_choices.append(f"{letter}. {option}")
        return self.choices_separator.join(formatted_choices)

    def format_prompt(self, item: Dict) -> str:
        """
        Format OmniBench item into prompt.

        Args:
            item: Dataset item with question and options fields

        Returns:
            Formatted prompt text
        """
        question = item.get(self.question_field, "").strip()
        options_str = item.get(self.options_field, "")

        # Parse options from string representation
        options_list = self.parse_options(options_str)

        # Format with A/B/C/D letters
        choices_text = self.format_choices_with_letters(options_list)

        # Apply user prompt template
        prompt = self.user_prompt_template.format(
            question=question, choices=choices_text
        )

        return prompt

    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Get audio and image paths for OmniBench item.

        Args:
            item: Dataset item with audio_path and image_path fields

        Returns:
            Dictionary with 'audio_path' and 'image_path' keys
        """
        audio_rel_path = item.get(self.audio_path_field, "")
        image_rel_path = item.get(self.image_path_field, "")

        media_paths = {}

        if audio_rel_path:
            # Construct full audio path: {data_root}/audio/{filename}
            # The audio_path in dataset is like "media/audio/xxx.mp3"
            audio_filename = pathlib.Path(audio_rel_path).name
            audio_path = pathlib.Path(self.data_root) / "audio" / audio_filename
            media_paths["audio_path"] = str(audio_path)

        if image_rel_path:
            # Construct full image path: {data_root}/image/{filename}
            # The image_path in dataset is like "media/image/xxx.png"
            image_filename = pathlib.Path(image_rel_path).name
            image_path = pathlib.Path(self.data_root) / "image" / image_filename
            media_paths["image_path"] = str(image_path)

        return media_paths

    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer from model response.
        Tries to extract a letter (A/B/C/...) or match against option text.

        Args:
            response: Raw model output
            item: Dataset item (used for option matching)

        Returns:
            Extracted answer (letter, option text, or empty string)
        """
        # Remove think tags
        text = self.strip_think_tags(response)

        # Get the list of options to know valid letters
        options_str = item.get(self.options_field, "")
        options_list = self.parse_options(options_str)
        num_options = len(options_list)

        # Build valid letter pattern based on number of options
        # For 2 options: A|B, for 4 options: A|B|C|D, etc.
        valid_letters = [chr(65 + i) for i in range(min(num_options, 26))]
        letter_pattern = "|".join(valid_letters)

        # Try to extract letter from response
        # Look for standalone letter (e.g., "A", "B", "C")
        match = re.search(rf"\b({letter_pattern})\b", text, re.IGNORECASE)
        if match:
            return match.group(1).upper()

        # Check if first character is a valid letter
        text_stripped = text.strip()
        if text_stripped and text_stripped[0].upper() in valid_letters:
            return text_stripped[0].upper()

        # Fallback: Try to match response text against options directly
        # This handles cases where model outputs the full option text
        for i, option in enumerate(options_list):
            if option.strip().lower() in text.lower():
                # Return the corresponding letter
                return chr(65 + i) if i < 26 else ""

        # Last resort: return empty string
        return ""

    def get_answer_letter_from_text(
        self, answer_text: str, options_list: List[str]
    ) -> str:
        """
        Convert answer text to letter (A/B/C/...) by matching with options.
        Supports both exact match and substring match (for data quality issues).

        Args:
            answer_text: Full text of the correct answer
            options_list: List of all option texts

        Returns:
            Letter (A/B/C/...) corresponding to the matching option
        """
        answer_text = answer_text.strip()

        # Try exact match first
        for i, option in enumerate(options_list):
            if answer_text == option.strip():
                return chr(65 + i) if i < 26 else ""

        # Fallback 1: Check if answer is substring of any option
        # (handles cases where options have concatenated sentences)
        for i, option in enumerate(options_list):
            if answer_text in option:
                return chr(65 + i) if i < 26 else ""

        # Fallback 2: Check if any option is substring of answer
        for i, option in enumerate(options_list):
            if option.strip() in answer_text:
                return chr(65 + i) if i < 26 else ""

        # Last resort: return empty if no match
        return ""

    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate prediction against gold answer.
        Supports both letter-based (A/B/C) and text-based matching.

        Args:
            prediction: Extracted prediction (letter or text)
            item: Dataset item with answer field (full text)

        Returns:
            True if prediction matches gold answer
        """
        # Get gold answer text
        gold_text = self.get_gold_answer(item).strip()

        # Parse options to find which letter corresponds to gold answer
        options_str = item.get(self.options_field, "")
        options_list = self.parse_options(options_str)
        gold_letter = self.get_answer_letter_from_text(gold_text, options_list)

        # Clean prediction
        pred = prediction.strip().upper()

        if not pred:
            return False

        # Method 1: Compare letters directly
        if gold_letter and pred and len(pred) == 1 and pred.isalpha():
            return gold_letter == pred

        # Method 2: Convert prediction letter to text and compare
        if len(pred) == 1 and pred.isalpha():
            pred_idx = ord(pred) - 65  # A->0, B->1, etc.
            if 0 <= pred_idx < len(options_list):
                pred_text = options_list[pred_idx].strip()
                return pred_text == gold_text

        # Method 3: Direct text matching (fallback for non-letter predictions)
        pred_lower = prediction.strip().lower()
        gold_lower = gold_text.lower()

        # Check if prediction matches gold answer directly
        if pred_lower == gold_lower:
            return True

        # Check if prediction matches any option text (and it's the gold one)
        for i, option in enumerate(options_list):
            if pred_lower == option.strip().lower():
                return option.strip() == gold_text

        return False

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
            Item ID (index or fallback)
        """
        idx = item.get(self.index_field, item.get("id", "unknown"))
        return str(idx)

    def get_choices(self, item: Dict) -> List[str]:
        """
        Get list of choices for an item.

        Args:
            item: Dataset item

        Returns:
            List of choice strings
        """
        options_str = item.get(self.options_field, "")
        return self.parse_options(options_str)

    def get_task_type(self, item: Dict) -> str:
        """
        Get task type for an item.

        Args:
            item: Dataset item

        Returns:
            Task type string
        """
        return item.get(self.task_type_field, "")

    def get_audio_type(self, item: Dict) -> str:
        """
        Get audio type for an item.

        Args:
            item: Dataset item

        Returns:
            Audio type string (speech, sound event, or music)
        """
        return item.get(self.audio_type_field, "")
