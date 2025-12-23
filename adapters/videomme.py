"""
VideoMME benchmark adapter.

VideoMME is a comprehensive video understanding benchmark covering multiple domains
(Knowledge, Reasoning, Perception) with various task types including counting,
object recognition, information synopsis, and action reasoning.

Dataset structure:
- JSONL format with one question per line
- Each item contains: question_id, videoID, question, options, answer
- Options are stored as string-encoded list (e.g., "['A. option1' 'B. option2']")
- Videos located at: ./benchmarks/VideoMME/data/{videoID}.mp4
"""

import ast
import pathlib
import re
from typing import Dict, List, Optional

from .base import BaseAdapter


class VideoMMEAdapter(BaseAdapter):
    """
    Adapter for VideoMME video understanding benchmark.

    Handles loading JSONL data, parsing string-encoded options,
    and evaluating multiple-choice answers.
    """

    def __init__(self, config: Dict):
        """
        Initialize VideoMME adapter.

        Args:
            config: Configuration dictionary with dataset settings
        """
        super().__init__(config)

        # Field mappings
        self.question_id_field = self.field_mappings.get(
            "question_id_field", "question_id"
        )
        self.video_id_field = self.field_mappings.get("video_id_field", "videoID")
        self.question_field = self.field_mappings.get("question_field", "question")
        self.answer_field = self.field_mappings.get("answer_field", "answer")
        self.options_field = self.field_mappings.get("options_field", "options")
        self.duration_field = self.field_mappings.get("duration_field", "duration")
        self.domain_field = self.field_mappings.get("domain_field", "domain")
        self.sub_category_field = self.field_mappings.get(
            "sub_category_field", "sub_category"
        )
        self.task_type_field = self.field_mappings.get("task_type_field", "task_type")

    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load VideoMME dataset from JSONL file.

        Args:
            limit: Maximum number of items to load (0 = all)

        Returns:
            List of dataset items
        """
        # Load JSONL data
        items = self.load_json_or_jsonl(self.dataset_path)

        if limit > 0:
            items = items[:limit]

        return items

    def _parse_options(self, options_str: str) -> List[str]:
        """
        Parse options from string representation to list.

        The options field is stored as a string like:
        "['A. option1' 'B. option2' 'C. option3']"
        Note: Options are space-separated strings, not comma-separated!

        Args:
            options_str: String representation of options

        Returns:
            List of option strings without letter prefixes
        """
        if not options_str:
            return []

        # The format is ['A. text' 'B. text' ...] with space separation, not commas
        # Strategy: Split by patterns like ' "A. or ' 'A. that indicate option boundaries
        # Then clean up and extract the option text
        
        # Remove outer brackets
        options_str = options_str.strip()
        if options_str.startswith('[') and options_str.endswith(']'):
            options_str = options_str[1:-1].strip()
        
        # Split on quote + letter + period patterns that mark option starts
        # This regex splits before each new option (either 'A. or "A.)
        # But we keep the delimiter in the results
        parts = re.split(r'(?=["\'][A-Z]\.)', options_str)
        
        options = []
        for part in parts:
            part = part.strip()
            if not part:
                continue
            
            # Extract quoted content
            # Try to match 'text' or "text" (handling apostrophes inside)
            match = re.match(r'^["\'](.+?)["\']$', part)
            if match:
                opt_text = match.group(1).strip()
            else:
                # Try without quotes if pattern didn't match
                opt_text = part.strip('\'"')
            
            # Remove letter prefix (A., B., C., etc.)
            match = re.match(r'^([A-Z])\.\s*(.+)$', opt_text, re.DOTALL)
            if match:
                options.append(match.group(2).strip())
            elif opt_text:
                options.append(opt_text)
        
        if options:
            return options

        # Fallback: Try standard Python list format (with commas)
        try:
            # First add commas between space-separated strings to make it valid Python
            # Convert ['str1' 'str2'] to ['str1', 'str2']
            fixed_str = re.sub(r'(["\'])\s+(["\'])', r'\1, \2', '[' + options_str + ']')
            parsed = ast.literal_eval(fixed_str)
            if isinstance(parsed, list):
                cleaned = []
                for opt in parsed:
                    opt_str = str(opt).strip()
                    # Remove "A. ", "B. ", etc. prefix
                    match = re.match(r'^[A-Z]\.\s*(.+)$', opt_str, re.DOTALL)
                    if match:
                        cleaned.append(match.group(1).strip())
                    else:
                        cleaned.append(opt_str)
                return cleaned
        except (ValueError, SyntaxError):
            pass

        # Last resort: return empty list
        return []

    def format_prompt(self, item: Dict) -> str:
        """
        Format VideoMME item into prompt with video.

        Args:
            item: Dataset item with question and options

        Returns:
            Formatted prompt text
        """
        question = item.get(self.question_field, "").strip()
        options_str = item.get(self.options_field, "")

        # Parse options from string representation
        options = self._parse_options(options_str)

        # Format options with letter prefixes (A, B, C, D, ...)
        choices_text = "\n".join(
            [f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options)]
        )

        prompt = self.user_prompt_template.format(
            question=question, choices=choices_text
        )

        return prompt

    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Get video path for VideoMME item.

        Args:
            item: Dataset item with videoID

        Returns:
            Dict with video_path
        """
        media_paths = {}

        video_id = item.get(self.video_id_field, "")
        if video_id:
            video_path = pathlib.Path(self.data_root) / "data" / f"{video_id}.mp4"
            media_paths["video_path"] = str(video_path)

        return media_paths

    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer letter from model response.

        Args:
            response: Raw model output
            item: Dataset item (for context)

        Returns:
            Extracted answer letter (A/B/C/D)
        """
        # Remove think tags
        text = self.strip_think_tags(response).strip()

        # Get options to determine valid letters
        options_str = item.get(self.options_field, "")
        options = self._parse_options(options_str)
        num_choices = len(options) if options else 4  # Default to 4 if parsing fails
        valid_letters = [chr(65 + i) for i in range(num_choices)]  # A, B, C, D...
        letter_pattern = "|".join(valid_letters)

        # Look for standalone letter (most reliable)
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

    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate prediction against gold answer.

        Args:
            prediction: Extracted prediction (letter)
            item: Dataset item with answer field

        Returns:
            True if prediction matches gold answer
        """
        gold_answer = self.get_gold_answer(item)

        if not prediction or not gold_answer:
            return False

        # Case-insensitive exact match on letters
        return prediction.strip().upper() == gold_answer.strip().upper()

    def get_gold_answer(self, item: Dict) -> str:
        """
        Get gold answer from item.

        Args:
            item: Dataset item

        Returns:
            Gold answer letter
        """
        answer = item.get(self.answer_field, "")
        return str(answer).strip().upper()

    def get_item_id(self, item: Dict) -> str:
        """
        Get unique ID for dataset item.

        Args:
            item: Dataset item

        Returns:
            Question ID
        """
        return item.get(self.question_id_field, "unknown")

    def get_choices(self, item: Dict) -> Optional[List[str]]:
        """
        Get list of choices for the item.

        Args:
            item: Dataset item

        Returns:
            List of choice strings without letter prefixes
        """
        options_str = item.get(self.options_field, "")
        return self._parse_options(options_str)

    def is_multiple_choice(self, item: Dict) -> bool:
        """
        Check if item is multiple choice (always True for VideoMME).

        Args:
            item: Dataset item

        Returns:
            True (all VideoMME items are MCQ)
        """
        return True

