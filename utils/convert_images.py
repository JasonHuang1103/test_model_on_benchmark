#!/usr/bin/env python3
"""
Convert base64-encoded images in JSONL file to PNG files and update the JSONL.
Handles duplicate images by reusing the same PNG file.
"""

import json
import base64
import hashlib
import os
from pathlib import Path
from PIL import Image
import io


def get_image_hash(image_data):
    """Compute hash of image data to detect duplicates."""
    return hashlib.md5(image_data).hexdigest()


def decode_base64_image(base64_str):
    """
    Decode base64 image string.
    Handles both raw base64 and data URI formats.
    """
    # Remove data URI prefix if present (e.g., "data:image/jpeg;base64,")
    if ',' in base64_str:
        base64_str = base64_str.split(',')[-1]
    
    # Note: The leading "/" in the data is part of the base64 encoding, not a prefix
    # "/" is a valid base64 character (it encodes to 0x3F)
    
    # Add padding if necessary (base64 strings must be multiples of 4)
    missing_padding = len(base64_str) % 4
    if missing_padding:
        base64_str += '=' * (4 - missing_padding)
    
    try:
        image_data = base64.b64decode(base64_str)
        return image_data
    except Exception as e:
        print(f"Error decoding base64: {e}")
        return None


def convert_to_png(image_data):
    """Convert image data to PNG format."""
    try:
        # Open image from bytes
        img = Image.open(io.BytesIO(image_data))
        
        # Convert to RGB if necessary (for formats like RGBA)
        if img.mode in ('RGBA', 'LA', 'P'):
            # Create a white background
            rgb_img = Image.new('RGB', img.size, (255, 255, 255))
            if img.mode == 'P':
                img = img.convert('RGBA')
            rgb_img.paste(img, mask=img.split()[-1] if img.mode in ('RGBA', 'LA') else None)
            img = rgb_img
        elif img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Save as PNG
        png_buffer = io.BytesIO()
        img.save(png_buffer, format='PNG')
        return png_buffer.getvalue()
    except Exception as e:
        print(f"Error converting to PNG: {e}")
        return None


def process_jsonl(input_file, output_file, images_dir):
    """
    Process JSONL file: convert images to PNG and update JSONL.
    
    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file
        images_dir: Directory to save PNG images
    """
    # Create images directory if it doesn't exist
    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    
    # Track image hashes to detect duplicates
    image_hash_to_path = {}
    
    # Statistics
    total_lines = 0
    processed_images = 0
    duplicate_images = 0
    errors = 0
    
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:
        
        for line_num, line in enumerate(infile, 1):
            total_lines += 1
            
            try:
                # Parse JSON line
                data = json.loads(line.strip())
                
                # Check for 'image' or 'image_path' field
                image_field = None
                image_value = None
                
                if 'image' in data:
                    image_field = 'image'
                    image_value = data['image']
                elif 'image_path' in data:
                    image_field = 'image_path'
                    image_value = data['image_path']
                
                if image_field and image_value:
                    # Decode base64 image
                    image_data = decode_base64_image(image_value)
                    
                    if image_data:
                        # Compute hash to detect duplicates
                        image_hash = get_image_hash(image_data)
                        
                        # Check if we've seen this image before
                        if image_hash in image_hash_to_path:
                            # Reuse existing PNG file
                            relative_path = image_hash_to_path[image_hash]
                            duplicate_images += 1
                        else:
                            # Convert to PNG
                            png_data = convert_to_png(image_data)
                            
                            if png_data:
                                # Save PNG file
                                png_filename = f"{image_hash}.png"
                                png_path = images_dir / png_filename
                                
                                with open(png_path, 'wb') as png_file:
                                    png_file.write(png_data)
                                
                                # Store relative path (relative to output JSONL location)
                                relative_path = os.path.join(images_dir.name, png_filename)
                                image_hash_to_path[image_hash] = relative_path
                                processed_images += 1
                            else:
                                print(f"Warning: Failed to convert image on line {line_num}")
                                errors += 1
                                # Keep original value if conversion fails
                                relative_path = image_value
                        
                        # Replace image field with relative path
                        data[image_field] = relative_path
                    else:
                        print(f"Warning: Failed to decode image on line {line_num}")
                        errors += 1
                
                # Write updated JSON line
                outfile.write(json.dumps(data, ensure_ascii=False) + '\n')
                
            except json.JSONDecodeError as e:
                print(f"Error parsing JSON on line {line_num}: {e}")
                errors += 1
                # Write original line if JSON parsing fails
                outfile.write(line)
            except Exception as e:
                print(f"Unexpected error on line {line_num}: {e}")
                errors += 1
                # Write original line if processing fails
                outfile.write(line)
    
    # Print statistics
    print(f"\nProcessing complete!")
    print(f"Total lines processed: {total_lines}")
    print(f"New images converted: {processed_images}")
    print(f"Duplicate images reused: {duplicate_images}")
    print(f"Errors: {errors}")
    print(f"Images saved to: {images_dir}")
    print(f"Output JSONL: {output_file}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Convert base64 images in JSONL to PNG files"
    )
    parser.add_argument(
        "input_file",
        help="Input JSONL file path"
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output JSONL file path (default: input_file with '_converted' suffix)"
    )
    parser.add_argument(
        "-d", "--images-dir",
        default="images",
        help="Directory to save PNG images (default: 'images')"
    )
    
    args = parser.parse_args()
    
    # Determine output file path
    if args.output is None:
        input_path = Path(args.input_file)
        output_path = input_path.parent / f"{input_path.stem}_converted{input_path.suffix}"
        args.output = str(output_path)
    
    # Process the file
    process_jsonl(args.input_file, args.output, args.images_dir)

