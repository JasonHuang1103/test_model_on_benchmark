"""
VideoMMMU benchmark adapter.

VideoMMMU is a multimodal video understanding benchmark spanning three cognitive levels:
- Perception: Direct observation and recognition
- Comprehension: Understanding relationships and concepts
- Adaptation: Applying knowledge to new scenarios

Dataset structure:
- Three JSON files (adaptation_video.json, perception_video.json, comprehension_video.json)
- Each with nested dict: {category: {index: {id, question, options, answer, question_type}}}
- Question types: "multiple-choice" (default) or "open" (free response)
- MCQ: Answer is a letter (A-J+) that indexes into the options list
- Open: Answer is free-form text (typically numeric)
- Images path: ./benchmarks/VideoMMMU/image/{id}.png
"""

import pathlib
import re
from typing import Dict, List, Optional

from .base import BaseAdapter


class VideoMMMUAdapter(BaseAdapter):
    """
    Adapter for VideoMMMU video understanding benchmark.

    Handles loading from three separate JSON files, flattening nested structure,
    and supporting both multiple-choice and open (free response) questions.
    """

    def __init__(self, config: Dict):
        """
        Initialize VideoMMMU adapter.

        Args:
            config: Configuration dictionary with dataset settings
        """
        super().__init__(config)

        # Field mappings
        self.id_field = self.field_mappings.get("id_field", "id")
        self.question_field = self.field_mappings.get("question_field", "question")
        self.answer_field = self.field_mappings.get("answer_field", "answer")
        self.options_field = self.field_mappings.get("options_field", "options")
        self.category_field = self.field_mappings.get("category_field", "category")
        self.question_type_field = self.field_mappings.get(
            "question_type_field", "question_type"
        )
        
        # Get prompt templates for different question types
        self.mcq_prompt_template = self.prompt_template.get("mcq", self.user_prompt_template)
        self.open_prompt_template = self.prompt_template.get("open", self.user_prompt_template)

    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load and flatten VideoMMMU dataset from three JSON files.

        Combines adaptation_video.json, perception_video.json, and comprehension_video.json
        into a single flat list of items.

        Args:
            limit: Maximum number of items to load (0 = all)

        Returns:
            List of dataset items
        """
        # Load all three datasets
        data_root = pathlib.Path(self.data_root)
        dataset_files = [
            "adaptation_video.json",
            "perception_video.json",
            "comprehension_video.json",
        ]

        all_items = []

        for dataset_file in dataset_files:
            dataset_path = data_root / "data" / dataset_file
            if not dataset_path.exists():
                print(f"Warning: {dataset_path} not found, skipping...")
                continue

            # Load JSON data
            data = self.load_json_or_jsonl(str(dataset_path))

            # Extract category name from file (e.g., "adaptation_video.json" -> "Adaptation")
            category = dataset_file.replace("_video.json", "").capitalize()

            # Flatten nested structure
            if isinstance(data, dict) and category in data:
                category_data = data[category]
                for idx, item in category_data.items():
                    # Add metadata
                    item["category"] = category
                    item["dataset_file"] = dataset_file
                    all_items.append(item)

        if limit > 0:
            all_items = all_items[:limit]

        return all_items

    def format_prompt(self, item: Dict) -> str:
        """
        Format VideoMMMU item into prompt with image placeholder.

        Handles both multiple-choice and open (free response) questions.

        Args:
            item: Dataset item with question and options

        Returns:
            Formatted prompt text
        """
        question = item.get(self.question_field, "").strip()
        
        # Remove <image 1> tag from question if present
        # The image will be passed separately via media_paths
        question = re.sub(r"<image \d+>", "", question).strip()

        # Check if this is an open question
        if self.is_multiple_choice(item):
            # Multiple choice question
            options = item.get(self.options_field, [])
            
            # Format options with letter prefixes (A, B, C, ...)
            choices_text = "\n".join(
                [f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options)]
            )

            prompt = self.mcq_prompt_template.format(
                question=question, choices=choices_text
            )
        else:
            # Open question (free response)
            prompt = self.open_prompt_template.format(question=question)

        return prompt

    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Get image path for VideoMMMU item.

        Args:
            item: Dataset item with id

        Returns:
            Dict with image_path
        """
        media_paths = {}

        item_id = item.get(self.id_field, "")
        if item_id:
            image_path = pathlib.Path(self.data_root) / "image" / f"{item_id}.png"
            media_paths["image_path"] = str(image_path)

        return media_paths

    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer from model response.

        For MCQ: Extracts letter (A/B/C/D/...)
        For open: Extracts numeric or short text answer

        Args:
            response: Raw model output
            item: Dataset item (for context)

        Returns:
            Extracted answer (letter for MCQ, text/number for open)
        """
        # Remove think tags
        text = self.strip_think_tags(response).strip()

        if self.is_multiple_choice(item):
            # Multiple choice: extract letter
            options = item.get(self.options_field, [])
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
                if option.lower() in text.lower():
                    return chr(65 + i)

            # Fallback: return first word or first character
            words = text.split()
            if words:
                first_word = words[0].strip(".,;:!?")
                if first_word and first_word[0].upper() in valid_letters:
                    return first_word[0].upper()

            return text[:1].upper() if text else ""
        else:
            # Open question: extract numeric or short text answer
            # Split into sentences and take the first one
            sentences = re.split(r'[.!?]\s+', text)
            first_sentence = sentences[0].strip() if sentences else text

            # Try to extract a number (most open questions are numeric)
            numbers = re.findall(r'-?\d+\.?\d*', first_sentence)
            if numbers:
                return numbers[0]

            # For non-numeric, return first few words
            words = first_sentence.split()
            if words:
                return " ".join(words[:5])  # Return up to 5 words

            return first_sentence if first_sentence else text

    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate prediction against gold answer.

        For MCQ: Case-insensitive letter matching
        For open: Numeric comparison with tolerance or text matching

        Args:
            prediction: Extracted prediction (letter for MCQ, text/number for open)
            item: Dataset item with answer field

        Returns:
            True if prediction matches gold answer
        """
        gold_answer = self.get_gold_answer(item)

        if not prediction or not gold_answer:
            return False

        if self.is_multiple_choice(item):
            # Multiple choice: case-insensitive exact match on letters
            return prediction.strip().upper() == gold_answer.strip().upper()
        else:
            # Open question: numeric or text comparison
            pred_clean = prediction.strip().lower()
            gold_clean = gold_answer.strip().lower()

            # Direct match
            if pred_clean == gold_clean:
                return True

            # Try numeric comparison
            try:
                pred_num = float(prediction.strip())
                gold_num = float(gold_answer.strip())
                # Allow small tolerance for floating point (0.1% or 0.01 absolute)
                tolerance = max(0.01, abs(gold_num) * 0.001)
                return abs(pred_num - gold_num) <= tolerance
            except (ValueError, AttributeError):
                pass

            # Check if prediction contains the gold answer (or vice versa)
            if gold_clean in pred_clean or pred_clean in gold_clean:
                return True

            return False

    def get_gold_answer(self, item: Dict) -> str:
        """
        Get gold answer from item.

        For MCQ: Answer field contains a letter (A-J+) that represents the correct option
        For open: Answer field contains free-form text (typically numeric)

        Args:
            item: Dataset item

        Returns:
            Gold answer (letter for MCQ, text/number for open)
        """
        answer = item.get(self.answer_field, "")
        answer_str = str(answer).strip()
        
        # For MCQ, uppercase the letter; for open questions, keep as-is
        if self.is_multiple_choice(item):
            return answer_str.upper()
        else:
            return answer_str

    def get_item_id(self, item: Dict) -> str:
        """
        Get unique ID for dataset item.

        Args:
            item: Dataset item

        Returns:
            Item ID
        """
        return item.get(self.id_field, "unknown")

    def get_choices(self, item: Dict) -> Optional[List[str]]:
        """
        Get list of choices for the item.

        Args:
            item: Dataset item

        Returns:
            List of choice strings (None for open questions)
        """
        if self.is_multiple_choice(item):
            return item.get(self.options_field, [])
        else:
            return None

    def is_multiple_choice(self, item: Dict) -> bool:
        """
        Check if item is multiple choice.

        Args:
            item: Dataset item

        Returns:
            True if MCQ, False if open question
        """
        question_type = item.get(self.question_type_field, "multiple-choice")
        return question_type != "open"
    
    def get_question_type(self, item: Dict) -> str:
        """
        Get the question type for the item.

        Args:
            item: Dataset item

        Returns:
            Question type string ("multiple-choice" or "open")
        """
        return item.get(self.question_type_field, "multiple-choice")
