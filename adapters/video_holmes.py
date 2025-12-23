#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video-Holmes adapter.

Video-Holmes is a comprehensive video reasoning benchmark that evaluates models'
ability to understand complex narratives, temporal relationships, and causal reasoning
in video content.

Dataset format:
- video ID: Video filename (without .mp4 extension)
- Question ID: Unique integer identifier
- Question Type: One of SR, IMC, TCI, TA, MHR, PAR, CTI
- Question: Question text
- Options: Dictionary with keys A, B, C, D, E, F (up to 6 options)
- Answer: Single uppercase letter (A-F)
- Explanation: Gold reasoning/explanation

The adapter supports:
- Variable number of options (2-6+, typically 6)
- Think-tag format for reasoning (<think>...</think><answer>X</answer>)
- Flexible answer extraction with multiple fallback strategies
- Video-only input (no audio)
"""

import pathlib
import re
from typing import Dict, List, Optional

from .base import BaseAdapter


class VideoHolmesAdapter(BaseAdapter):
    """Adapter for Video-Holmes video reasoning benchmark."""

    def __init__(self, config: Dict):
        super().__init__(config)

        # Extract field mappings
        self.question_id_field = self.field_mappings.get(
            "question_id_field", "Question ID"
        )
        self.question_type_field = self.field_mappings.get(
            "question_type_field", "Question Type"
        )
        self.question_field = self.field_mappings.get("question_field", "Question")
        self.options_field = self.field_mappings.get("options_field", "Options")
        self.answer_field = self.field_mappings.get("answer_field", "Answer")
        self.video_id_field = self.field_mappings.get("video_id_field", "video ID")
        self.explanation_field = self.field_mappings.get(
            "explanation_field", "Explanation"
        )

    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load Video-Holmes dataset from JSON file.

        Args:
            limit: Number of items to load (0 = all)

        Returns:
            List of dataset items
        """
        items = self.load_json_or_jsonl(self.dataset_path)
        if limit > 0:
            items = items[:limit]
        return items

    def format_options(self, options: Dict[str, str]) -> str:
        """
        Format options dictionary into a string.

        Args:
            options: Dictionary with keys A, B, C, D, E, F, etc.

        Returns:
            Formatted string like "A: option1, B: option2, ..."
        """
        # Sort by key to ensure consistent order
        sorted_options = sorted(options.items())
        return ", ".join([f"{key}: {value}" for key, value in sorted_options])

    def format_prompt(self, item: Dict) -> str:
        """
        Format Video-Holmes item into prompt.

        Args:
            item: Dataset item with question and options fields

        Returns:
            Formatted prompt text
        """
        question = item.get(self.question_field, "").strip()
        options = item.get(self.options_field, {})

        # Format options
        options_text = self.format_options(options)

        # Apply user prompt template
        prompt = self.user_prompt_template.format(
            question=question, options=options_text
        )

        return prompt

    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Get video path for Video-Holmes item.

        Args:
            item: Dataset item with video ID field

        Returns:
            Dictionary with 'video_path' key
        """
        video_id = item.get(self.video_id_field, "")

        media_paths = {}
        if video_id:
            # Construct full video path: {data_root}/{video_id}.mp4
            video_path = pathlib.Path(self.data_root) / f"{video_id}.mp4"
            media_paths["video_path"] = str(video_path)

        return media_paths

    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer from model response.

        Video-Holmes expects answers in format:
        <think>reasoning</think><answer>X</answer>

        Falls back to searching for letter if tags not found.

        Args:
            response: Raw model output
            item: Dataset item (used for option validation)

        Returns:
            Extracted answer letter (A-F) or empty string
        """
        # Remove any outer think tags first (but keep inner content for searching)
        text = self.strip_think_tags(response)

        # Get valid options for this question
        options = item.get(self.options_field, {})
        valid_letters = sorted(options.keys())

        # Method 1: Try to extract from <answer> tags
        answer_pattern = r"<answer>\s*([A-Z])\s*</answer>"
        match = re.search(answer_pattern, response, re.IGNORECASE)
        if match:
            letter = match.group(1).upper()
            if letter in valid_letters:
                return letter

        # Method 2: Look for patterns like "A ", "A:", "[A", "A)", "(A)"
        for letter in valid_letters:
            patterns = [
                rf"\b{letter}\s",  # "A "
                rf"\b{letter}:",  # "A:"
                rf"\[{letter}[\],]",  # "[A]" or "[A,"
                rf"\({letter}\)",  # "(A)"
                rf"\b{letter}\)",  # "A)"
            ]
            for pattern in patterns:
                if re.search(pattern, text):
                    return letter

        # Method 3: Look for standalone letter (must be word boundary)
        for letter in valid_letters:
            if re.search(rf"\b{letter}\b", text):
                return letter

        # Method 4: Just check if letter appears anywhere (last resort)
        for letter in valid_letters:
            if letter in text:
                return letter

        # No valid answer found
        return ""

    def extract_reasoning(self, response: str) -> str:
        """
        Extract reasoning from <think> tags.

        Args:
            response: Raw model output

        Returns:
            Extracted reasoning text or empty string
        """
        think_pattern = r"<think>\s*(.*?)\s*</think>"
        matches = re.findall(think_pattern, response, re.DOTALL)
        if matches:
            # Return the last think block if multiple
            return matches[-1].strip()
        return ""

    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate prediction against gold answer.

        Args:
            prediction: Extracted prediction (should be single letter A-F)
            item: Dataset item with answer field

        Returns:
            True if prediction matches gold answer
        """
        gold_answer = self.get_gold_answer(item).strip().upper()
        pred = prediction.strip().upper()

        if not pred or not gold_answer:
            return False

        return pred == gold_answer

    def get_gold_answer(self, item: Dict) -> str:
        """
        Get gold answer from item.

        Args:
            item: Dataset item

        Returns:
            Gold answer letter (A-F)
        """
        return item.get(self.answer_field, "").strip()

    def get_item_id(self, item: Dict) -> str:
        """
        Get unique identifier for an item.

        Args:
            item: Dataset item

        Returns:
            Item ID (Question ID)
        """
        qid = item.get(self.question_id_field, "unknown")
        return str(qid)

    def get_choices(self, item: Dict) -> List[str]:
        """
        Get list of choice texts for an item.

        Args:
            item: Dataset item

        Returns:
            List of choice strings (values from options dict)
        """
        options = item.get(self.options_field, {})
        # Return values in sorted key order
        return [options[key] for key in sorted(options.keys())]

    def get_question_type(self, item: Dict) -> str:
        """
        Get question type for an item.

        Args:
            item: Dataset item

        Returns:
            Question type string (SR, IMC, TCI, TA, MHR, PAR, CTI)
        """
        return item.get(self.question_type_field, "")

    def get_explanation(self, item: Dict) -> str:
        """
        Get gold explanation for an item.

        Args:
            item: Dataset item

        Returns:
            Explanation text
        """
        return item.get(self.explanation_field, "")

    def get_video_id(self, item: Dict) -> str:
        """
        Get video ID for an item.

        Args:
            item: Dataset item

        Returns:
            Video ID string
        """
        return item.get(self.video_id_field, "")
