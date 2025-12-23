#!/usr/bin/env python3
"""
Media File Validation Script

Performs sanity checks on images, audio, and video files in a directory.
Verifies files are valid and can be decoded/processed without actually converting
or fully decoding them. This is a validation check, not a conversion process.

Usage:
    python validate_media.py <directory_path> [options]

Example:
    python validate_media.py benchmarks/VideoMME/data/ --verbose
"""

import argparse
import os
import sys
import logging
from pathlib import Path
from typing import List, Tuple, Dict
import subprocess
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import partial

# Image validation
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    logging.warning("PIL/Pillow not available. Image validation will be skipped.")

# Video validation
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    logging.warning("OpenCV not available. Video validation will be limited.")

# Audio validation
try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False

try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False

# Progress bar
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# File type definitions
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.tif', '.webp', '.ico', '.svg'}
AUDIO_EXTENSIONS = {'.mp3', '.wav', '.flac', '.aac', '.ogg', '.m4a', '.wma', '.opus', '.mp4'}  # mp4 can be audio-only
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.webm', '.m4v', '.wmv', '.mpg', '.mpeg', '.3gp'}


def check_ffmpeg_available() -> bool:
    """Check if ffmpeg is available in the system."""
    try:
        subprocess.run(['ffmpeg', '-version'], 
                      stdout=subprocess.PIPE, 
                      stderr=subprocess.PIPE, 
                      timeout=5,
                      check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return False


def validate_image(file_path: Path, verbose: bool = False) -> Tuple[bool, str]:
    """
    Validate an image file structure and decodability (sanity check only).
    Does not convert or fully decode the image - just verifies it's valid.
    """
    if not PIL_AVAILABLE:
        return None, "PIL/Pillow not available"
    
    try:
        # verify() checks file structure without fully decoding pixel data
        with Image.open(file_path) as img:
            img.verify()
        # Reopen for format check (verify() closes the file) - minimal metadata read
        with Image.open(file_path) as img:
            format_check = img.format
            size = img.size
        return True, f"Valid ({format_check}, {size[0]}x{size[1]})"
    except Exception as e:
        error_msg = str(e)
        if verbose:
            logger.debug(f"Image validation error for {file_path}: {error_msg}")
        return False, f"Invalid file: {error_msg}"


def validate_video_opencv(file_path: Path, verbose: bool = False) -> Tuple[bool, str]:
    """
    Validate a video file using OpenCV (sanity check only).
    Checks if file can be opened and metadata read - does not decode frames.
    """
    if not CV2_AVAILABLE:
        return None, "OpenCV not available"
    
    try:
        cap = cv2.VideoCapture(str(file_path))
        if not cap.isOpened():
            return False, "Cannot open video file"
        
        # Get video properties without reading frames (metadata check only)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Quick check: verify we can at least get frame count (indicates valid structure)
        if frame_count <= 0 and width <= 0:
            cap.release()
            return False, "Invalid video structure - cannot read metadata"
        
        cap.release()
        return True, f"Valid (FPS: {fps:.2f}, Frames: {frame_count}, {width}x{height})"
    except Exception as e:
        error_msg = str(e)
        if verbose:
            logger.debug(f"OpenCV validation error for {file_path}: {error_msg}")
        return False, f"Invalid file: {error_msg}"


def validate_video_ffmpeg(file_path: Path, verbose: bool = False) -> Tuple[bool, str]:
    """Validate a video file using ffmpeg (more robust)."""
    if not check_ffmpeg_available():
        return None, "ffmpeg not available"
    
    try:
        # Use ffprobe to get video info without decoding full video
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=codec_name,width,height,r_frame_rate,duration,nb_frames',
            '-of', 'json',
            str(file_path)
        ]
        
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=True
        )
        
        data = json.loads(result.stdout.decode('utf-8'))
        if 'streams' in data and len(data['streams']) > 0:
            stream = data['streams'][0]
            codec = stream.get('codec_name', 'unknown')
            width = stream.get('width', '?')
            height = stream.get('height', '?')
            duration = stream.get('duration', '?')
            return True, f"Valid (codec: {codec}, {width}x{height}, duration: {duration}s)"
        else:
            return False, "No video stream found"
            
    except subprocess.TimeoutExpired:
        return False, "Timeout while checking video"
    except subprocess.CalledProcessError as e:
        error_msg = e.stderr.decode('utf-8', errors='ignore') if e.stderr else str(e)
        if verbose:
            logger.debug(f"ffmpeg validation error for {file_path}: {error_msg}")
        return False, f"Invalid file: {error_msg.strip()}"
    except Exception as e:
        error_msg = str(e)
        if verbose:
            logger.debug(f"Video validation error for {file_path}: {error_msg}")
        return False, f"Invalid file: {error_msg}"


def validate_audio_soundfile(file_path: Path, verbose: bool = False) -> Tuple[bool, str]:
    """Validate an audio file using soundfile."""
    if not SOUNDFILE_AVAILABLE:
        return None, "soundfile not available"
    
    try:
        with sf.SoundFile(str(file_path)) as f:
            samplerate = f.samplerate
            frames = f.frames
            channels = f.channels
            subtype = f.subtype
            # Try to read a small chunk to verify decodability
            f.seek(0)
            data = f.read(frames=min(1000, frames))
        return True, f"Valid (rate: {samplerate}Hz, channels: {channels}, frames: {frames}, format: {subtype})"
    except Exception as e:
        error_msg = str(e)
        if verbose:
            logger.debug(f"soundfile validation error for {file_path}: {error_msg}")
        return False, f"Decode error: {error_msg}"


def validate_audio_pydub(file_path: Path, verbose: bool = False) -> Tuple[bool, str]:
    """
    Validate an audio file using pydub (sanity check only).
    Note: pydub may load file metadata. For faster checks, prefer ffprobe validation.
    """
    if not PYDUB_AVAILABLE:
        return None, "pydub not available"
    
    try:
        # from_file reads file header/metadata to verify structure
        audio = AudioSegment.from_file(str(file_path))
        duration = len(audio) / 1000.0  # Convert to seconds
        channels = audio.channels
        frame_rate = audio.frame_rate
        return True, f"Valid (duration: {duration:.2f}s, rate: {frame_rate}Hz, channels: {channels})"
    except Exception as e:
        error_msg = str(e)
        if verbose:
            logger.debug(f"pydub validation error for {file_path}: {error_msg}")
        return False, f"Invalid file: {error_msg}"


def validate_audio_ffmpeg(file_path: Path, verbose: bool = False) -> Tuple[bool, str]:
    """Validate an audio file using ffmpeg."""
    if not check_ffmpeg_available():
        return None, "ffmpeg not available"
    
    try:
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-select_streams', 'a:0',
            '-show_entries', 'stream=codec_name,sample_rate,channels,duration',
            '-of', 'json',
            str(file_path)
        ]
        
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=True
        )
        
        data = json.loads(result.stdout.decode('utf-8'))
        if 'streams' in data and len(data['streams']) > 0:
            stream = data['streams'][0]
            codec = stream.get('codec_name', 'unknown')
            sample_rate = stream.get('sample_rate', '?')
            channels = stream.get('channels', '?')
            duration = stream.get('duration', '?')
            return True, f"Valid (codec: {codec}, rate: {sample_rate}Hz, channels: {channels}, duration: {duration}s)"
        else:
            return False, "No audio stream found"
            
    except subprocess.TimeoutExpired:
        return False, "Timeout while checking audio"
    except subprocess.CalledProcessError as e:
        error_msg = e.stderr.decode('utf-8', errors='ignore') if e.stderr else str(e)
        if verbose:
            logger.debug(f"ffmpeg validation error for {file_path}: {error_msg}")
        return False, f"Invalid file: {error_msg.strip()}"
    except Exception as e:
        error_msg = str(e)
        if verbose:
            logger.debug(f"Audio validation error for {file_path}: {error_msg}")
        return False, f"Invalid file: {error_msg}"


def get_file_type(file_path: Path) -> str:
    """Determine file type from extension."""
    ext = file_path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return 'image'
    elif ext in VIDEO_EXTENSIONS:
        return 'video'
    elif ext in AUDIO_EXTENSIONS:
        return 'audio'
    else:
        return 'unknown'


def validate_file(file_path: Path, use_ffmpeg: bool = True, verbose: bool = False) -> Tuple[str, bool, str]:
    """Validate a single media file."""
    file_type = get_file_type(file_path)
    
    if file_type == 'unknown':
        return file_type, None, "Unknown file type"
    
    if file_type == 'image':
        valid, msg = validate_image(file_path, verbose)
        return file_type, valid, msg
    
    elif file_type == 'video':
        # Try ffmpeg first (more robust), fallback to OpenCV
        if use_ffmpeg and check_ffmpeg_available():
            valid, msg = validate_video_ffmpeg(file_path, verbose)
            if valid is not None:  # None means method not available, False means failed
                return file_type, valid, msg
        # Fallback to OpenCV
        if CV2_AVAILABLE:
            valid, msg = validate_video_opencv(file_path, verbose)
            return file_type, valid, msg
        return file_type, None, "No video validation methods available"
    
    elif file_type == 'audio':
        # Try multiple methods for robustness
        if use_ffmpeg and check_ffmpeg_available():
            valid, msg = validate_audio_ffmpeg(file_path, verbose)
            if valid is not None:
                return file_type, valid, msg
        
        if PYDUB_AVAILABLE:
            valid, msg = validate_audio_pydub(file_path, verbose)
            if valid is not None:
                return file_type, valid, msg
        
        if SOUNDFILE_AVAILABLE:
            valid, msg = validate_audio_soundfile(file_path, verbose)
            if valid is not None:
                return file_type, valid, msg
        
        return file_type, None, "No audio validation methods available"
    
    return file_type, None, "Unknown file type"


def validate_file_wrapper(args_tuple: Tuple) -> Tuple[str, str, bool, str]:
    """Wrapper function for parallel processing."""
    file_path_str, directory_str, use_ffmpeg, verbose = args_tuple
    file_path = Path(file_path_str)
    directory = Path(directory_str)
    
    file_type, valid, msg = validate_file(file_path, use_ffmpeg=use_ffmpeg, verbose=verbose)
    relative_path = str(file_path.relative_to(directory))
    return relative_path, file_type, valid, msg


def scan_directory(directory: Path, recursive: bool = True, use_ffmpeg: bool = True, 
                  verbose: bool = False, num_workers: int = None, use_threading: bool = False) -> Dict:
    """Scan directory for media files and validate them."""
    results = {
        'total_files': 0,
        'valid_files': 0,
        'invalid_files': 0,
        'skipped_files': 0,
        'by_type': {
            'image': {'total': 0, 'valid': 0, 'invalid': 0},
            'video': {'total': 0, 'valid': 0, 'invalid': 0},
            'audio': {'total': 0, 'valid': 0, 'invalid': 0},
        },
        'issues': []
    }
    
    # Find all media files
    all_extensions = IMAGE_EXTENSIONS | AUDIO_EXTENSIONS | VIDEO_EXTENSIONS
    pattern = '**/*' if recursive else '*'
    
    media_files = []
    for ext in all_extensions:
        files = list(directory.glob(f'{pattern}{ext}'))
        files += list(directory.glob(f'{pattern}{ext.upper()}'))
        media_files.extend(files)
    
    # Remove duplicates and sort
    media_files = sorted(set(media_files))
    results['total_files'] = len(media_files)
    
    logger.info(f"Found {len(media_files)} media files to validate")
    
    # Determine number of workers (default to CPU count, but limit for I/O bound tasks)
    if num_workers is None:
        import multiprocessing
        num_workers = min(multiprocessing.cpu_count(), 8)  # Cap at 8 for I/O bound tasks
    
    # Prepare arguments for parallel processing
    validate_args = [
        (str(file_path), str(directory), use_ffmpeg, verbose)
        for file_path in media_files
    ]
    
    # Choose executor type
    ExecutorClass = ThreadPoolExecutor if use_threading else ProcessPoolExecutor
    
    # Validate files in parallel with progress indicator
    progress_bar = None
    processed_count = 0
    last_log_count = 0
    log_interval = max(1, len(media_files) // 100)  # Log every 1% or every file if < 100 files
    
    if TQDM_AVAILABLE:
        # Always show progress bar with detailed stats
        progress_bar = tqdm(
            total=len(media_files), 
            desc="Validating",
            unit="file",
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] ✓{postfix[0]} ✗{postfix[1]}',
            postfix=[0, 0],
            dynamic_ncols=True
        )
    else:
        # Fallback: simple logging-based progress
        logger.info(f"Processing {len(media_files)} files (showing progress every {log_interval} files)...")
    
    try:
        with ExecutorClass(max_workers=num_workers) as executor:
            future_to_file = {
                executor.submit(validate_file_wrapper, args): args[0]
                for args in validate_args
            }
            
            for future in as_completed(future_to_file):
                processed_count += 1
                
                try:
                    relative_path, file_type, valid, msg = future.result()
                    file_path = directory / relative_path
                    
                    if file_type == 'unknown':
                        results['skipped_files'] += 1
                    else:
                        results['by_type'][file_type]['total'] += 1
                        
                        if valid is True:
                            results['valid_files'] += 1
                            results['by_type'][file_type]['valid'] += 1
                            if verbose:
                                logger.debug(f"✓ {file_path}: {msg}")
                        elif valid is False:
                            results['invalid_files'] += 1
                            results['by_type'][file_type]['invalid'] += 1
                            issue = {
                                'file': relative_path,
                                'type': file_type,
                                'status': 'INVALID',
                                'message': msg
                            }
                            results['issues'].append(issue)
                            if verbose:
                                logger.warning(f"✗ {file_path}: {msg}")
                        else:  # valid is None (method not available)
                            results['skipped_files'] += 1
                            if verbose:
                                logger.warning(f"? {file_path}: {msg}")
                    
                    # Update progress bar or log progress
                    if progress_bar:
                        progress_bar.update(1)
                        # Update valid/invalid counts in progress bar
                        if file_type != 'unknown':
                            progress_bar.postfix[0] = results['valid_files']
                            progress_bar.postfix[1] = results['invalid_files']
                            progress_bar.refresh()
                    elif processed_count - last_log_count >= log_interval:
                        # Simple progress logging when tqdm is not available
                        percentage = (processed_count / len(media_files)) * 100
                        logger.info(f"Progress: {processed_count}/{len(media_files)} ({percentage:.1f}%) - Valid: {results['valid_files']}, Invalid: {results['invalid_files']}")
                        last_log_count = processed_count
                        
                except Exception as e:
                    relative_path = future_to_file[future]
                    logger.error(f"Error processing {relative_path}: {e}")
                    results['skipped_files'] += 1
                    # Update progress even on error
                    if progress_bar:
                        progress_bar.update(1)
                    elif processed_count - last_log_count >= log_interval:
                        percentage = (processed_count / len(media_files)) * 100
                        logger.info(f"Progress: {processed_count}/{len(media_files)} ({percentage:.1f}%) - Valid: {results['valid_files']}, Invalid: {results['invalid_files']}")
                        last_log_count = processed_count
    finally:
        if progress_bar:
            progress_bar.close()
    
    return results


def print_summary(results: Dict, directory: Path):
    """Print validation summary."""
    print("\n" + "="*80)
    print("MEDIA VALIDATION SUMMARY")
    print("="*80)
    print(f"Directory: {directory}")
    print(f"\nTotal files found: {results['total_files']}")
    print(f"  ✓ Valid:     {results['valid_files']}")
    print(f"  ✗ Invalid:   {results['invalid_files']}")
    print(f"  ? Skipped:   {results['skipped_files']}")
    
    print("\nBreakdown by type:")
    for file_type, stats in results['by_type'].items():
        if stats['total'] > 0:
            print(f"  {file_type.upper()}:")
            print(f"    Total:   {stats['total']}")
            print(f"    Valid:   {stats['valid']}")
            print(f"    Invalid: {stats['invalid']}")
    
    if results['issues']:
        print(f"\n{'='*80}")
        print(f"FILES WITH ISSUES ({len(results['issues'])}):")
        print("="*80)
        for issue in results['issues']:
            print(f"\n  ✗ {issue['file']}")
            print(f"    Type:    {issue['type']}")
            print(f"    Issue:   {issue['message']}")
    else:
        print("\n✓ All files validated successfully!")
    
    print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Validate media files (images, audio, video) for decoding issues',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Validate all media files in default directory (./test_base_model/benchmarks)
  python validate_media.py
  
  # Validate all media files in a specific directory
  python validate_media.py benchmarks/VideoMME/data/
  
  # Validate with verbose output
  python validate_media.py /path/to/media/ --verbose
  
  # Non-recursive scan (default is recursive)
  python validate_media.py /path/to/media/ --no-recursive
  
  # Save results to JSON
  python validate_media.py /path/to/media/ --output results.json
        """
    )
    parser.add_argument(
        'directory',
        type=str,
        nargs='?',
        default='./benchmarks',
        help='Path to directory containing media files (default: ./benchmarks)'
    )
    parser.add_argument(
        '--no-recursive',
        action='store_true',
        help='Do not recursively scan subdirectories'
    )
    parser.add_argument(
        '--no-ffmpeg',
        action='store_true',
        help='Do not use ffmpeg (use only Python libraries)'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        help='Save results to JSON file'
    )
    parser.add_argument(
        '-j', '--jobs',
        type=int,
        default=None,
        help='Number of parallel workers (default: auto-detect, max 8)'
    )
    parser.add_argument(
        '--use-threading',
        action='store_true',
        help='Use threading instead of multiprocessing (recommended for I/O bound tasks like file validation)'
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # Check directory exists
    directory = Path(args.directory)
    if not directory.exists():
        logger.error(f"Directory does not exist: {directory}")
        sys.exit(1)
    
    if not directory.is_dir():
        logger.error(f"Path is not a directory: {directory}")
        sys.exit(1)
    
    # Check available tools
    logger.info("Checking available validation tools...")
    if PIL_AVAILABLE:
        logger.info("  ✓ PIL/Pillow available for images")
    if CV2_AVAILABLE:
        logger.info("  ✓ OpenCV available for videos")
    if SOUNDFILE_AVAILABLE:
        logger.info("  ✓ soundfile available for audio")
    if PYDUB_AVAILABLE:
        logger.info("  ✓ pydub available for audio")
    if check_ffmpeg_available():
        logger.info("  ✓ ffmpeg/ffprobe available")
    else:
        logger.warning("  ✗ ffmpeg/ffprobe not available (install for better validation)")
    
    # Scan and validate
    logger.info(f"Scanning directory: {directory}")
    if args.jobs is not None:
        logger.info(f"Using {args.jobs} parallel workers ({'threading' if args.use_threading else 'multiprocessing'})")
    results = scan_directory(
        directory,
        recursive=not args.no_recursive,
        use_ffmpeg=not args.no_ffmpeg,
        verbose=args.verbose,
        num_workers=args.jobs,
        use_threading=args.use_threading
    )
    
    # Print summary
    print_summary(results, directory)
    
    # Save to JSON if requested
    if args.output:
        output_path = Path(args.output)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to: {output_path}")
    
    # Exit with error code if invalid files found
    if results['invalid_files'] > 0:
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == '__main__':
    main()
