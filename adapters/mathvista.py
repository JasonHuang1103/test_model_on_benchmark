#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MathVista adapter.

MathVista is a comprehensive benchmark for mathematical reasoning on visual contexts.
It includes diverse mathematical reasoning tasks across multiple domains with various
question types (multi-choice and free-form) and answer types (integer, float, list, text).

Dataset format:
- pid: Problem ID
- question: Question text
- image: Relative path to image file
- choices: List of choices for multi-choice questions (None for free-form)
- answer: Ground truth answer
- question_type: 'multi_choice' or 'free_form'
- answer_type: 'integer', 'float', 'list', or 'text'
- unit: Unit of measurement (if applicable)
- precision: Decimal precision for float answers
- metadata: Additional metadata (category, grade, skills, etc.)
"""

import pathlib
import re
from typing import Dict, List, Optional

from .base import BaseAdapter


class MathVistaAdapter(BaseAdapter):
    """Adapter for MathVista mathematical visual reasoning benchmark."""

    def __init__(self, config: Dict):
        """
        Initialize MathVista adapter.

        Expected config keys:
        - dataset_path: Path to test.json or testmini.json file
        - data_root: Root directory containing image files
        - prompt_template: Dict with 'system' and 'user' keys
        - field_mappings: Field names for question, answer, image, etc.
        """
        super().__init__(config)

        # Extract field mappings with defaults
        self.question_field = self.field_mappings.get("question_field", "question")
        self.answer_field = self.field_mappings.get("answer_field", "answer")
        self.image_path_field = self.field_mappings.get("image_path_field", "image")
        self.id_field = self.field_mappings.get("id_field", "pid")
        self.choices_field = self.field_mappings.get("choices_field", "choices")
        self.question_type_field = self.field_mappings.get("question_type_field", "question_type")
        self.answer_type_field = self.field_mappings.get("answer_type_field", "answer_type")
        self.precision_field = self.field_mappings.get("precision_field", "precision")

    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load MathVista dataset from JSON file.

        Args:
            limit: Number of items to load (0 = all)

        Returns:
            List of dataset items
        """
        # Load JSON as dictionary with pid as keys
        data_dict = self.load_json_or_jsonl(self.dataset_path)
        
        # Convert to list
        items = []
        for pid, item in data_dict.items():
            # Ensure pid is in the item
            if 'pid' not in item:
                item['pid'] = pid
            items.append(item)
        
        if limit > 0:
            items = items[:limit]
        
        return items

    def format_prompt(self, item: Dict) -> str:
        """
        Format MathVista item into prompt.

        Args:
            item: Dataset item with question and optional choices

        Returns:
            Formatted prompt text
        """
        question = item.get(self.question_field, "").strip()
        question_type = item.get(self.question_type_field, "free_form")
        choices = item.get(self.choices_field)

        # For multi-choice questions, include choices
        if question_type == "multi_choice" and choices:
            choices_text = "\n".join([f"{chr(65+i)}. {choice}" for i, choice in enumerate(choices)])
            prompt_text = f"{question}\n\nChoices:\n{choices_text}"
        else:
            prompt_text = question

        # Apply user prompt template
        if self.user_prompt_template:
            return self.user_prompt_template.format(question=prompt_text)
        else:
            return prompt_text

    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Get image path for MathVista item.

        Args:
            item: Dataset item with image field

        Returns:
            Dictionary with 'image_path' key
        """
        image_rel_path = item.get(self.image_path_field, "")

        media_paths = {}

        if image_rel_path:
            # image_rel_path is like "images/1.jpg"
            # Construct absolute path from data_root
            image_path = pathlib.Path(self.data_root) / image_rel_path
            media_paths["image_path"] = str(image_path)

        return media_paths

    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer from model response based on question and answer type.

        Args:
            response: Raw model output
            item: Dataset item (for context)

        Returns:
            Extracted answer text
        """
        # Remove think tags
        text = self.strip_think_tags(response)

        question_type = item.get(self.question_type_field, "free_form")
        answer_type = item.get(self.answer_type_field, "integer")
        choices = item.get(self.choices_field)

        # For multi-choice, try to extract the choice letter or text
        if question_type == "multi_choice" and choices:
            # First, check if any choice appears in the response (most reliable)
            for choice in choices:
                if str(choice) in text or str(choice).lower() in text.lower():
                    return choice
            
            # Try to find choice letter (A, B, C, D)
            # Look for patterns like "answer is A" or "(A)" or "option A"
            text_upper = text.upper()
            letter_patterns = [
                r'(?:ANSWER\s+IS|ANSWER:|OPTION|CHOICE)\s*\(?([A-D])\)?',
                r'\(([A-D])\)',
                r'^([A-D])[\s\.]',  # Letter at start
                r'\b([A-D])\b',  # Standalone letter
            ]
            
            for pattern in letter_patterns:
                letter_match = re.search(pattern, text_upper)
                if letter_match:
                    letter = letter_match.group(1)
                    idx = ord(letter) - ord('A')
                    if 0 <= idx < len(choices):
                        return choices[idx]

        # For free-form questions, extract based on answer type
        if answer_type == "integer":
            # Try to extract integer
            int_matches = re.findall(r'-?\d+', text)
            if int_matches:
                return int_matches[0]
        
        elif answer_type == "float":
            # Try to extract float
            float_matches = re.findall(r'-?\d+\.?\d*', text)
            if float_matches:
                return float_matches[0]
        
        elif answer_type == "list":
            # Try to extract list-like pattern [a, b, c]
            list_match = re.search(r'\[(.*?)\]', text)
            if list_match:
                return list_match.group(0)

        # Common answer patterns
        patterns = [
            r"(?:the answer is|answer:|answer is|answer:|is)\s*[:\-]?\s*([^\n.]+)",
            r"(?:therefore|thus|so),?\s+(?:the answer is)?\s*([^\n.]+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, text.lower(), re.IGNORECASE)
            if match:
                extracted = match.group(1).strip()
                # Clean up common artifacts
                extracted = extracted.strip('.,;:!?')
                return extracted

        # Fallback: take first sentence
        sentences = text.strip().split('.')
        if sentences and len(sentences[0].strip()) < 100:
            return sentences[0].strip()

        return text.strip()

    def normalize_answer(self, answer: str, item: Dict) -> Optional[str]:
        """
        Normalize answer based on answer type and precision.

        Args:
            answer: Raw answer string
            item: Dataset item with answer_type and precision

        Returns:
            Normalized answer or None if invalid
        """
        if not answer:
            return None

        answer_type = item.get(self.answer_type_field, "integer")
        precision = item.get(self.precision_field, 1)
        question_type = item.get(self.question_type_field, "free_form")
        choices = item.get(self.choices_field)

        try:
            if question_type == "multi_choice" and choices:
                # For multi-choice, answer should match one of the choices
                answer = str(answer).strip()
                if answer in choices:
                    return answer
                # Try to find closest match (case-insensitive)
                for choice in choices:
                    if str(choice).lower() == answer.lower():
                        return choice
                return None

            elif answer_type == "integer":
                # Convert to integer
                return str(int(float(answer)))

            elif answer_type == "float":
                # Round to specified precision
                return str(round(float(answer), int(precision)))

            elif answer_type == "list":
                # Return as string representation
                return str(answer)

            else:
                # text type - return as is
                return str(answer).strip()

        except (ValueError, TypeError):
            return None

    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate prediction against gold answer with type-aware matching.

        Args:
            prediction: Extracted prediction
            item: Dataset item with answer and type information

        Returns:
            True if prediction matches gold answer
        """
        gold_answer = self.get_gold_answer(item)

        if not prediction or not gold_answer:
            return False

        # Normalize both prediction and gold answer
        norm_pred = self.normalize_answer(prediction, item)
        norm_gold = self.normalize_answer(gold_answer, item)

        if norm_pred is None or norm_gold is None:
            return False

        # Compare normalized answers
        return norm_pred == norm_gold

    def get_gold_answer(self, item: Dict) -> str:
        """
        Get gold answer from item.

        Args:
            item: Dataset item

        Returns:
            Gold answer text
        """
        return str(item.get(self.answer_field, "")).strip()

    def get_item_id(self, item: Dict) -> str:
        """
        Get unique identifier for an item.

        Args:
            item: Dataset item

        Returns:
            Item ID (problem ID)
        """
        return str(item.get(self.id_field, "unknown"))

    def get_question_type(self, item: Dict) -> str:
        """
        Get question type for the item.

        Args:
            item: Dataset item

        Returns:
            Question type (multi_choice or free_form)
        """
        question_type = item.get(self.question_type_field, "free_form")
        answer_type = item.get(self.answer_type_field, "integer")
        return f"{question_type}/{answer_type}"

    def get_choices(self, item: Dict) -> Optional[List[str]]:
        """
        Get list of choices for the item (if multi-choice).

        Args:
            item: Dataset item

        Returns:
            List of choice strings, or None if not multi-choice
        """
        choices = item.get(self.choices_field)
        if choices:
            return [str(c) for c in choices]
        return None

    def is_multiple_choice(self, item: Dict) -> bool:
        """
        Check if item is multiple choice.

        Args:
            item: Dataset item

        Returns:
            True if MCQ, False if free-form
        """
        return item.get(self.question_type_field, "free_form") == "multi_choice"

