#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Daily-Omni benchmark adapter.

Daily-Omni is a video-based multimodal MCQ benchmark that tests:
- AV Event Alignment
- Event Sequence
- Reasoning
- Inference

Dataset format:
- Question: Question text
- Choice: List of answer choices (A/B/C/D format)
- Answer: Correct answer letter (A/B/C/D)
- video_id: Video identifier
- Type: Question type
- Explaination: Explanation of the answer
"""

import pathlib
import re
from typing import Dict, List, Optional

from .base import BaseAdapter


class DailyOmniAdapter(BaseAdapter):
    """Adapter for Daily-Omni video MCQ benchmark."""

    def __init__(self, config: Dict):
        """
        Initialize Daily-Omni adapter.

        Expected config keys:
        - dataset_path: Path to qa.json or qa_example.json
        - data_root: Directory containing video files (e.g., benchmarks/Daily-Omni/Videos/)
        - prompt_template: Dict with 'system' and 'user' keys
        - field_mappings: Field names for question, choices, answer, etc.
        """
        super().__init__(config)

        # Extract field mappings with defaults
        self.question_field = self.field_mappings.get("question_field", "Question")
        self.choices_field = self.field_mappings.get("choices_field", "Choice")
        self.answer_field = self.field_mappings.get("answer_field", "Answer")
        self.video_id_field = self.field_mappings.get("video_id_field", "video_id")
        self.choices_separator = self.field_mappings.get("choices_separator", "\n")

    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load Daily-Omni dataset.

        Args:
            limit: Number of items to load (0 = all)

        Returns:
            List of dataset items
        """
        items = self.load_json_or_jsonl(self.dataset_path)
        if limit > 0:
            items = items[:limit]
        return items

    def format_prompt(self, item: Dict) -> str:
        """
        Format Daily-Omni item into prompt.

        Args:
            item: Dataset item with Question and Choice fields

        Returns:
            Formatted prompt text
        """
        question = item.get(self.question_field, "").strip()
        choices_list = item.get(self.choices_field, [])

        # Join choices into string
        choices_text = self.choices_separator.join(choices_list)

        # Apply user prompt template
        prompt = self.user_prompt_template.format(
            question=question, choices=choices_text
        )

        return prompt

    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Get video path for Daily-Omni item.

        Daily-Omni uses video files in subdirectories: {video_id}/{video_id}_video.mp4

        Args:
            item: Dataset item with video_id field

        Returns:
            Dictionary with 'video_path' key
        """
        video_id = item.get(self.video_id_field, "")
        if not video_id:
            return {}

        # Construct video path: {data_root}/{video_id}/{video_id}_video.mp4
        video_filename = f"{video_id}_video.mp4"
        video_path = pathlib.Path(self.data_root) / video_id / video_filename

        return {"video_path": str(video_path)}

    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer letter (A/B/C/D) from model response.

        Args:
            response: Raw model output
            item: Dataset item (for reference)

        Returns:
            Extracted answer letter (A/B/C/D) or empty string
        """
        # Remove think tags
        text = self.strip_think_tags(response)

        # Extract first occurrence of A/B/C/D
        match = re.search(r"\b([ABCD])\b", text)
        if match:
            return match.group(1)

        # If no clear letter, return cleaned text
        return text.strip()[:1].upper() if text.strip() else ""

    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate prediction against gold answer.

        Args:
            prediction: Extracted prediction (should be A/B/C/D)
            item: Dataset item with Answer field

        Returns:
            True if prediction matches gold answer
        """
        gold = self.get_gold_answer(item).strip().upper()
        pred = prediction.strip().upper()

        # Extract first letter for comparison
        if gold and pred:
            return gold[0] == pred[0]

        return False

    def get_gold_answer(self, item: Dict) -> str:
        """
        Get gold answer from item.

        Args:
            item: Dataset item

        Returns:
            Gold answer letter (A/B/C/D)
        """
        answer = item.get(self.answer_field, "").strip().upper()
        # Return first letter only
        return answer[0] if answer else ""

    def get_item_id(self, item: Dict) -> str:
        """
        Get unique identifier for an item.

        Args:
            item: Dataset item

        Returns:
            Item ID (video_id or fallback)
        """
        return item.get(self.video_id_field, item.get("id", "unknown"))

    def get_choices(self, item: Dict) -> List[str]:
        """
        Get list of choices for an item.

        Args:
            item: Dataset item

        Returns:
            List of choice strings
        """
        return item.get(self.choices_field, [])
