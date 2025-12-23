"""
WorldSense benchmark adapter.

WorldSense is a multimodal video understanding benchmark with 1662 videos
and 3172 tasks across 26 task types in 3 domains (Understanding, Recognition, Reasoning).

Dataset structure:
- Nested dict: {video_id: {metadata + task0, task1, ...}}
- Each task is a multiple-choice question with candidates
- Video path: ./benchmarks/WorldSense/videos/{video_id}.mp4
"""

import pathlib
import re
from typing import Dict, List, Optional

from .base import BaseAdapter


class WorldSenseAdapter(BaseAdapter):
    """
    Adapter for WorldSense video understanding benchmark.

    Handles flattening of nested structure (video -> tasks) and
    formatting of multiple-choice questions with video input.
    """

    def __init__(self, config: Dict):
        """
        Initialize WorldSense adapter.

        Args:
            config: Configuration dictionary with dataset settings
        """
        super().__init__(config)

        # Field mappings
        self.video_id_field = self.field_mappings.get("video_id_field", "video_id")
        self.question_field = self.field_mappings.get("question_field", "question")
        self.answer_field = self.field_mappings.get("answer_field", "answer")
        self.candidates_field = self.field_mappings.get(
            "candidates_field", "candidates"
        )
        self.task_domain_field = self.field_mappings.get(
            "task_domain_field", "task_domain"
        )
        self.task_type_field = self.field_mappings.get("task_type_field", "task_type")
        self.domain_field = self.field_mappings.get("domain_field", "domain")
        self.sub_category_field = self.field_mappings.get(
            "sub_category_field", "sub_category"
        )

    def load_dataset(self, limit: int = 0) -> List[Dict]:
        """
        Load and flatten WorldSense dataset.

        Converts nested structure {video_id: {task0: {...}, task1: {...}}}
        into flat list of task items.

        Args:
            limit: Maximum number of tasks to load (0 = all)

        Returns:
            List of task dictionaries
        """
        # Load the JSON data
        data = self.load_json_or_jsonl(self.dataset_path)

        # Flatten the nested structure
        tasks = []
        for video_id, video_data in data.items():
            # Extract video metadata
            video_metadata = {
                "video_id": video_data.get("video_id", video_id),
                "video_duration": video_data.get("video_duration", ""),
                "duration": video_data.get("duration", ""),
                "domain": video_data.get("domain", ""),
                "sub_category": video_data.get("sub_category", ""),
                "audio_class": video_data.get("audio_class", []),
                "video_caption": video_data.get("video_caption", ""),
            }

            # Extract all tasks for this video
            for key, value in video_data.items():
                if key.startswith("task") and isinstance(value, dict):
                    task = {**video_metadata, **value}
                    task["task_id"] = f"{video_id}_{key}"
                    tasks.append(task)

        if limit > 0:
            tasks = tasks[:limit]

        return tasks

    def format_prompt(self, item: Dict) -> str:
        """
        Format WorldSense task into prompt with video.

        Args:
            item: Task item with question and candidates

        Returns:
            Formatted prompt text
        """
        question = item.get(self.question_field, "").strip()
        candidates = item.get(self.candidates_field, [])

        # Format candidates (they already include letter prefixes like "A. ...")
        candidates_text = "\n".join(candidates)

        prompt = self.user_prompt_template.format(
            question=question, choices=candidates_text
        )

        return prompt

    def get_media_paths(self, item: Dict) -> Dict[str, str]:
        """
        Get video path for WorldSense task.

        Args:
            item: Task item with video_id

        Returns:
            Dict with video_path
        """
        media_paths = {}

        video_id = item.get(self.video_id_field, "")
        if video_id:
            video_path = pathlib.Path(self.data_root) / "videos" / f"{video_id}.mp4"
            media_paths["video_path"] = str(video_path)

        return media_paths

    def extract_answer(self, response: str, item: Dict) -> str:
        """
        Extract answer letter from model response.

        Args:
            response: Raw model output
            item: Task item (for context)

        Returns:
            Extracted answer letter (A/B/C/D)
        """
        # Remove think tags
        text = self.strip_think_tags(response).strip()

        # Get number of candidates to know valid letters
        candidates = item.get(self.candidates_field, [])
        num_choices = len(candidates)
        valid_letters = [chr(65 + i) for i in range(num_choices)]  # A, B, C, D...
        letter_pattern = "|".join(valid_letters)

        # Look for standalone letter
        match = re.search(rf"\b({letter_pattern})\b", text, re.IGNORECASE)
        if match:
            return match.group(1).upper()

        # Check first character
        if text and text[0].upper() in valid_letters:
            return text[0].upper()

        # Try to match candidate text
        for i, candidate in enumerate(candidates):
            # Remove letter prefix from candidate (e.g., "A. text" -> "text")
            candidate_text = re.sub(r"^[A-Z]\.\s*", "", candidate).strip()
            if candidate_text.lower() in text.lower():
                return chr(65 + i)

        # Fallback: return first word
        words = text.split()
        if words:
            return words[0]

        return text

    def evaluate_prediction(self, prediction: str, item: Dict) -> bool:
        """
        Evaluate prediction against gold answer.

        Args:
            prediction: Extracted prediction (letter)
            item: Task item with answer field

        Returns:
            True if prediction matches gold answer
        """
        gold_answer = self.get_gold_answer(item)

        if not prediction or not gold_answer:
            return False

        # Case-insensitive exact match
        return prediction.strip().upper() == gold_answer.strip().upper()

    def get_gold_answer(self, item: Dict) -> str:
        """
        Get gold answer from item.

        Args:
            item: Task item

        Returns:
            Gold answer letter
        """
        return item.get(self.answer_field, "")

    def get_item_id(self, item: Dict) -> str:
        """
        Get unique ID for task item.

        Args:
            item: Task item

        Returns:
            Task ID (format: {video_id}_{task_key})
        """
        return item.get("task_id", "unknown")

    def get_choices(self, item: Dict) -> Optional[List[str]]:
        """
        Get list of choices for the task.

        Args:
            item: Task item

        Returns:
            List of choice strings with letter prefixes
        """
        candidates = item.get(self.candidates_field, [])
        if candidates:
            # Remove letter prefixes for cleaner output
            return [re.sub(r"^[A-Z]\.\s*", "", c).strip() for c in candidates]
        return None

    def is_multiple_choice(self, item: Dict) -> bool:
        """
        Check if task is multiple choice (always True for WorldSense).

        Args:
            item: Task item

        Returns:
            True (all WorldSense tasks are MCQ)
        """
        return True
