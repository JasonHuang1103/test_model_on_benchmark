"""Benchmark adapters for different multimodal evaluation tasks."""

from .base import BaseAdapter
from .daily_omni import DailyOmniAdapter
from .omnibench import OmniBenchAdapter
from .video_holmes import VideoHolmesAdapter
from .videomme import VideoMMEAdapter
from .videommmu import VideoMMMUAdapter
from .vsi_bench import VSIBenchAdapter
from .mmar import MMARAdapter
from .mmau import MMAUAdapter
from .realworldqa import RealWorldQAAdapter
from .worldsense import WorldSenseAdapter
from .vstar import VstarAdapter
from .voicebench import VoiceBenchAdapter
from .chartqa import ChartQAAdapter
from .mathvista import MathVistaAdapter
from .mmbench import MMBenchAdapter

__all__ = [
    "BaseAdapter",
    "DailyOmniAdapter",
    "OmniBenchAdapter",
    "VideoHolmesAdapter",
    "VideoMMEAdapter",
    "VideoMMMUAdapter",
    "VSIBenchAdapter",
    "MMARAdapter",
    "MMAUAdapter",
    "RealWorldQAAdapter",
    "WorldSenseAdapter",
    "VstarAdapter",
    "VoiceBenchAdapter",
    "ChartQAAdapter",
    "MathVistaAdapter",
    "MMBenchAdapter",
]
