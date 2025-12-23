#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Base adapter class for benchmark evaluation.

All benchmark adapters should inherit from BaseAdapter and implement
the required methods.
"""

import json
import pathlib
import re
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any


class BaseAdapter(ABC):
    """
    Base adapter class for benchmark evaluation.

    Each benchmark adapter is responsible for:
    1. Loading benchmark data
    2. Formatting prompts
    3. Preprocessing media files
    4. Extracting predictions from model output
    5. Evaluating predictions against ground truth
    """

    def __init__(self, config: Dict):
        """
        Initialize adapter with benchmark configuration.

        Args:
            config: Benchmark configuration dictionary with keys like:
                - dataset_path: Path to dataset file
                - data_root: Root directory for media files
                - prompt_template: Prompt template with placeholders
                - system_prompt: System message for the model
                - field_mappings: Dict mapping standard fields to dataset fields
        """
        self.config = config
        self.dataset_path = config.get("dataset_path")
        self.data_root = config.get("data_root")
        self.prompt_template = config.get("prompt_template", {})
        self.system_prompt = self.prompt_template.get("system", "")
        self.user_prompt_template = self.prompt_template.get("user", "")
        self.field_mappings = config.get("field_mappings", {})

    @abstractmethod
    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load dataset items.

        Args:
            limit: Number of items to load (0 = all)

        Returns:
            List of dataset items (raw format from the benchmark)
        """
        pass

    @abstractmethod
    def format_prompt(self, item: Dict) -> str:
        """
        Format a single item into a prompt string.

        Args:
            item: Dataset item

        Returns:
            Formatted prompt text
        """
        pass

    @abstractmethod
    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Extract media file paths from a dataset item.

        Args:
            item: Dataset item

        Returns:
            Dictionary with keys like 'video_path', 'audio_path', 'image_path'
            Only include keys for media types that exist
        """
        pass

    @abstractmethod
    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer from model response.

        Args:
            response: Raw model output text
            item: Original dataset item (for context like choices)

        Returns:
            Extracted answer string
        """
        pass

    @abstractmethod
    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate whether prediction is correct.

        Args:
            prediction: Extracted prediction
            item: Original dataset item (contains ground truth)

        Returns:
            True if correct, False otherwise
        """
        pass

    def get_gold_answer(self, item: Dict) -> str:
        """
        Extract gold answer from dataset item.

        Args:
            item: Dataset item

        Returns:
            Gold answer string
        """
        answer_field = self.field_mappings.get("answer_field", "answer")
        return str(item.get(answer_field, ""))

    def strip_think_tags(self, text: str) -> str:
        """Remove <think>...</think> blocks from text."""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()

    def is_multiple_choice(self, item: Dict) -> bool:
        """
        Check if item is multiple choice.
        
        Default implementation returns True. Override in subclass if benchmark
        supports mixed question types (MCQ + open/free response).
        
        Args:
            item: Dataset item
            
        Returns:
            True if MCQ, False if open/free response
        """
        return True
    
    def get_question_type(self, item: Dict) -> str:
        """
        Get the question type for the item.
        
        Default implementation returns "multiple-choice". Override in subclass
        if benchmark supports mixed question types.
        
        Args:
            item: Dataset item
            
        Returns:
            Question type string (e.g., "multiple-choice", "open", "free-form")
        """
        return "multiple-choice" if self.is_multiple_choice(item) else "open"
    
    def get_item_id(self, item: Dict) -> str:
        """
        Get unique ID for dataset item.
        
        Default implementation looks for common ID fields. Override in subclass
        if dataset uses different ID field.
        
        Args:
            item: Dataset item
            
        Returns:
            Item ID string
        """
        id_field = self.field_mappings.get("id_field", "id")
        return str(item.get(id_field, item.get("question_id", "unknown")))
    
    def get_choices(self, item: Dict) -> Optional[List[str]]:
        """
        Get list of choices for the item.
        
        Default implementation returns None. Override in subclass for MCQ benchmarks.
        
        Args:
            item: Dataset item
            
        Returns:
            List of choice strings, or None if not applicable
        """
        return None

    def load_json_or_jsonl(self, file_path: str) -> List[Dict]:
        """
        Load data from JSON or JSONL file.

        Args:
            file_path: Path to JSON or JSONL file

        Returns:
            List of dictionaries
        """
        path = pathlib.Path(file_path)
        if path.suffix == ".jsonl":
            items = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        items.append(json.loads(line))
            return items
        else:
            return json.loads(path.read_text(encoding="utf-8"))

    def prepare_sample(self, item: Dict) -> Optional[Dict]:
        """
        Prepare a complete sample for inference.

        Args:
            item: Raw dataset item

        Returns:
            Dictionary with:
                - prompt_text: Formatted prompt
                - media_paths: Dict of media paths
                - gold: Gold answer
                - meta: Original item for reference
            Returns None if sample preparation fails
        """
        try:
            prompt_text = self.format_prompt(item)
            media_paths = self.get_media_paths(item)
            gold = self.get_gold_answer(item)

            # Check if required media exists
            missing = []
            for key, path in media_paths.items():
                if not pathlib.Path(path).exists():
                    missing.append(f"{key}: {path}")

            if missing:
                return {
                    "error": f"Missing media files: {', '.join(missing)}",
                    "meta": item,
                }

            return {
                "prompt_text": prompt_text,
                "media_paths": media_paths,
                "gold": gold,
                "meta": item,
            }
        except Exception as e:
            return {
                "error": f"Failed to prepare sample: {str(e)}",
                "meta": item,
            }
