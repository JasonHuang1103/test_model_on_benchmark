#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ChartQA adapter.

ChartQA is a benchmark for question answering about charts with visual and logical reasoning.
The dataset contains 2500 test samples with chart images and free-form questions requiring
numerical or textual answers.

Dataset format:
- imgname: Original chart filename
- query: Question text
- label: Ground truth answer (numeric or text)
- type: Question type (human or augmented)
- image_path: Relative path to chart image
"""

import pathlib
import re
from typing import Dict, List

from .base import BaseAdapter


class ChartQAAdapter(BaseAdapter):
    """Adapter for ChartQA visual question answering benchmark."""

    def __init__(self, config: Dict):
        """
        Initialize ChartQA adapter.

        Expected config keys:
        - dataset_path: Path to test.jsonl file
        - data_root: Root directory containing image files
        - prompt_template: Dict with 'system' and 'user' keys
        - field_mappings: Field names for question, answer, image, etc.
        """
        super().__init__(config)

        # Extract field mappings with defaults
        self.question_field = self.field_mappings.get("question_field", "query")
        self.answer_field = self.field_mappings.get("answer_field", "label")
        self.image_path_field = self.field_mappings.get("image_path_field", "image_path")
        self.id_field = self.field_mappings.get("id_field", "imgname")
        self.type_field = self.field_mappings.get("type_field", "type")

    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load ChartQA dataset from JSONL file.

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
        Format ChartQA item into prompt.

        Args:
            item: Dataset item with query field

        Returns:
            Formatted prompt text
        """
        question = item.get(self.question_field, "").strip()

        # Apply user prompt template
        if self.user_prompt_template:
            return self.user_prompt_template.format(question=question)
        else:
            return question

    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Get image path for ChartQA item.

        Args:
            item: Dataset item with image_path field

        Returns:
            Dictionary with 'image_path' key
        """
        image_rel_path = item.get(self.image_path_field, "")

        media_paths = {}

        if image_rel_path:
            # image_path is relative like "media/image/image_0.png"
            # Construct absolute path from data_root
            image_path = pathlib.Path(self.data_root) / image_rel_path
            media_paths["image_path"] = str(image_path)

        return media_paths

    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer from model response.

        For ChartQA, answers are typically short (numbers or brief text).
        We extract the most relevant part from the response.

        Args:
            response: Raw model output
            item: Dataset item (for context)

        Returns:
            Extracted answer text
        """
        # Remove think tags
        text = self.strip_think_tags(response)

        # Common answer patterns
        patterns = [
            r"(?:the answer is|answer:|answer is|answer:|the value is|value:)\s*[:\-]?\s*([^\n.]+)",
            r"(?:is|are|equals?|=)\s+([0-9]+\.?[0-9]*)",
            r"(?:there (?:are|is))\s+([0-9]+)",
            r"^([0-9]+\.?[0-9]*)$",  # Just a number
            r"^(yes|no)$",  # Yes/No answer
        ]

        # Try to extract using patterns
        text_lower = text.lower().strip()
        for pattern in patterns:
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                return match.group(1).strip()

        # If no pattern matches, take the first sentence or line
        lines = text.strip().split('\n')
        first_line = lines[0].strip()
        
        # If first line is short, use it
        if len(first_line) < 50:
            return first_line
        
        # Otherwise, take the first sentence
        sentences = first_line.split('.')
        if sentences:
            return sentences[0].strip()

        return text.strip()

    def normalize_text(self, text: str) -> str:
        """
        Normalize text for comparison.

        Args:
            text: Input text

        Returns:
            Normalized text
        """
        # Convert to lowercase
        text = text.lower().strip()
        
        # Remove punctuation at start/end
        text = text.strip('.,!?;:')
        
        # Normalize whitespace
        text = ' '.join(text.split())
        
        # Remove common prefixes
        for prefix in ['the answer is', 'answer:', 'answer is', 'it is', 'there are', 'there is']:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        
        return text

    def is_number(self, text: str) -> bool:
        """
        Check if text represents a number.

        Args:
            text: Input text

        Returns:
            True if text is a number
        """
        try:
            float(text)
            return True
        except ValueError:
            return False

    def numeric_match(self, pred: str, gold: str, tolerance: float = 0.05) -> bool:
        """
        Check if two numeric values match within tolerance.

        Args:
            pred: Predicted value
            gold: Gold value
            tolerance: Relative tolerance (default 5%)

        Returns:
            True if values match within tolerance
        """
        try:
            pred_num = float(pred)
            gold_num = float(gold)
            
            # Exact match
            if pred_num == gold_num:
                return True
            
            # Relative tolerance
            if gold_num == 0:
                return abs(pred_num) < 1e-6
            
            relative_error = abs(pred_num - gold_num) / abs(gold_num)
            return relative_error <= tolerance
        except (ValueError, TypeError):
            return False

    def text_match(self, pred: str, gold: str) -> bool:
        """
        Check if two text values match (relaxed matching).

        Args:
            pred: Predicted text
            gold: Gold text

        Returns:
            True if texts match
        """
        pred_norm = self.normalize_text(pred)
        gold_norm = self.normalize_text(gold)
        
        # Exact match after normalization
        if pred_norm == gold_norm:
            return True
        
        # Check if prediction contains gold answer
        if gold_norm in pred_norm:
            return True
        
        # Check if gold answer contains prediction (for partial matches)
        if pred_norm and pred_norm in gold_norm:
            return True
        
        # For yes/no questions, be more lenient
        if gold_norm in ['yes', 'no']:
            if gold_norm in pred_norm:
                return True
        
        return False

    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate prediction against gold answer using relaxed matching.

        Args:
            prediction: Extracted prediction
            item: Dataset item with label field

        Returns:
            True if prediction matches gold answer
        """
        gold_answer = self.get_gold_answer(item)

        if not prediction or not gold_answer:
            return False

        # Check if both are numbers
        if self.is_number(prediction) and self.is_number(gold_answer):
            return self.numeric_match(prediction, gold_answer)
        
        # Otherwise, use text matching
        return self.text_match(prediction, gold_answer)

    def get_gold_answer(self, item: Dict) -> str:
        """
        Get gold answer from item.

        Args:
            item: Dataset item

        Returns:
            Gold answer text
        """
        return item.get(self.answer_field, "").strip()

    def get_item_id(self, item: Dict) -> str:
        """
        Get unique identifier for an item.

        Args:
            item: Dataset item

        Returns:
            Item ID (image name)
        """
        imgname = item.get(self.id_field, "")
        # Remove extension for cleaner ID
        if imgname:
            return pathlib.Path(imgname).stem
        return "unknown"

    def get_question_type(self, item: Dict) -> str:
        """
        Get question type for the item.

        Args:
            item: Dataset item

        Returns:
            Question type (human or augmented)
        """
        return item.get(self.type_field, "unknown")

