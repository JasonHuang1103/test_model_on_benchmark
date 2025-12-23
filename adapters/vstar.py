"""
Adapter for V*Bench (Vstar) benchmark.
Evaluates visual search and reasoning capabilities on fine-grained visual attributes
and spatial relationships.
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

from .base import BaseAdapter


class VstarAdapter(BaseAdapter):
    """Adapter for V*Bench benchmark."""

    def __init__(self, config: Dict):
        super().__init__(config)

        # Extract field mappings with defaults for test_questions.jsonl format
        self.text_field = self.field_mappings.get(
            "text_field", "text"
        )  # Full question with choices
        self.image_field = self.field_mappings.get("image_field", "image")  # Image path
        self.label_field = self.field_mappings.get(
            "label_field", "label"
        )  # Answer letter
        self.question_id_field = self.field_mappings.get(
            "question_id_field", "question_id"
        )
        self.category_field = self.field_mappings.get("category_field", "category")

        # For compatibility with base adapter expectations
        self.question_field = self.text_field
        self.answer_field = self.label_field
        self.choices_field = "choices"  # We'll parse this from text

    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load V*Bench dataset from test_questions.jsonl file.

        Args:
            limit: Maximum number of items to load (0 = all)

        Returns:
            List of items, each containing text, image path, label, and metadata.
        """
        items = []
        dataset_path = Path(self.dataset_path)
        data_root = Path(self.config["data_root"])

        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

        # Load JSONL file
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                if limit > 0 and len(items) >= limit:
                    break

                line = line.strip()
                if not line:
                    continue

                item_data = json.loads(line)

                # Build full image path
                image_rel_path = item_data.get(self.image_field, "")
                image_full_path = data_root / image_rel_path

                # Create standardized item
                item = {
                    "text": item_data.get(self.text_field, ""),
                    "image_path": str(image_full_path),
                    "label": item_data.get(self.label_field, ""),
                    "question_id": item_data.get(self.question_id_field, ""),
                    "category": item_data.get(self.category_field, ""),
                }
                items.append(item)

        print(f"Loaded {len(items)} items from V*Bench")

        # Count by category
        categories = set(item["category"] for item in items)
        for cat in sorted(categories):
            count = sum(1 for item in items if item["category"] == cat)
            print(f"  {cat}: {count} items")

        return items

    def format_prompt(self, item: Dict) -> str:
        """
        Format V*Bench item into prompt.
        The text field already contains the full question with choices embedded.

        Args:
            item: Dictionary containing 'text' field

        Returns:
            Formatted prompt string (the text field as-is)
        """
        return item.get("text", "").strip()

    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Get media file paths for the item.

        Args:
            item: Dictionary containing 'image_path'

        Returns:
            Dictionary with 'image_path' key
        """
        image_path = item.get("image_path", "")
        if image_path:
            return {"image_path": image_path}
        return {}

    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer from model response.
        Looks for single letter (A/B/C/D) in the response.

        Args:
            response: Model's response text
            item: Original item dictionary (unused but kept for interface consistency)

        Returns:
            Extracted answer letter or empty string
        """
        # Remove think tags if present
        text = self.strip_think_tags(response).strip()

        # Look for standalone letter A, B, C, or D
        match = re.search(r"\b([A-D])\b", text, re.IGNORECASE)
        if match:
            return match.group(1).upper()

        # Check if response starts with a letter
        if text and text[0].upper() in ["A", "B", "C", "D"]:
            return text[0].upper()

        # Look for "answer is X" pattern
        match = re.search(r"answer\s+is\s+([A-D])", text, re.IGNORECASE)
        if match:
            return match.group(1).upper()

        # Look for option format like "(A)" or "A."
        match = re.search(r"[\(\[]([A-D])[\)\]]|([A-D])\.", text, re.IGNORECASE)
        if match:
            letter = match.group(1) or match.group(2)
            return letter.upper()

        return ""

    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate if prediction matches the gold answer.

        Args:
            prediction: Extracted prediction (letter A-D)
            item: Original item containing 'answer'

        Returns:
            True if prediction matches gold answer, False otherwise
        """
        if not prediction:
            return False

        gold_answer = self.get_gold_answer(item)

        # Case-insensitive comparison
        return prediction.strip().upper() == gold_answer.strip().upper()

    def get_gold_answer(self, item: Dict) -> str:
        """
        Get gold answer from item.
        For V*Bench, the answer is in the 'label' field (A, B, C, D).

        Args:
            item: Item dictionary

        Returns:
            Gold answer letter
        """
        return item.get("label", "").strip()

    def get_choices(self, item: Dict) -> Optional[List[str]]:
        """
        Get choices for the item.
        Parses choices from the text field which has format:
        "Question\n(A) option1\n(B) option2\n..."

        Args:
            item: Item dictionary containing 'text'

        Returns:
            List of option strings (with labels like "A. option1")
        """
        text = item.get("text", "")
        choices = []

        # Extract lines that match the pattern (A), (B), (C), (D)
        for line in text.split("\n"):
            line = line.strip()
            # Match lines like "(A) option text" or "A) option text"
            if re.match(r"^\(?[A-D]\)", line):
                choices.append(line)

        return choices if choices else None

    def get_item_id(self, item: Dict) -> str:
        """
        Get unique identifier for an item.

        Args:
            item: Dataset item

        Returns:
            Item ID (question_id)
        """
        return str(item.get("question_id", "unknown"))
