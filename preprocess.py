import os
import pandas as pd
import kagglehub
import requests
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
from tqdm import tqdm
import numpy as np
import json
from io import BytesIO
import time

# Create necessary directories
os.makedirs("dataset/images", exist_ok=True)
os.makedirs("embeddings", exist_ok=True)
os.makedirs("vectordb", exist_ok=True)

# Download dataset
print("Downloading Amazon Product Dataset 2020...")
path = kagglehub.dataset_download("promptcloud/amazon-product-dataset-2020")
path = os.path.join(os.path.join(path,"home"),"sdf")
print(f"Dataset path: {path}")

print("Loading dataset...")
csv_file = os.listdir(path)[0]
data_file = os.path.join(path, csv_file)
df = pd.read_csv(data_file)

# Preprocessing
print("Preprocessing data...")
columns_to_use = ['Uniq Id', 'Product Name', 'Category', 'Selling Price', 
                 'About Product', 'Product Specification', 'Image']
df = df[[col for col in columns_to_use if col in df.columns]]
df = df.dropna(subset=['Product Name']).fillna("")
df['description'] = df['Product Name'] + ' ' + df['About Product'] + ' ' + df['Product Specification']
df['description'] = df['description'].str.strip()

# OPTIMIZATION: Limit dataset size for faster processing
# Change MAX_PRODUCTS to process more/fewer items
MAX_PRODUCTS = None  # Process only first 500 products (change to None for all)
if MAX_PRODUCTS and len(df) > MAX_PRODUCTS:
    print(f"⚠️  Limiting dataset to first {MAX_PRODUCTS} products for faster processing")
    df = df.head(MAX_PRODUCTS)

# Save preprocessed data
df.to_csv("dataset/preprocessed_data.csv", index=False)
print(f"Preprocessed data saved with {len(df)} products")

# PERFORMANCE CONFIGURATION
SKIP_IMAGES = False  # Set to True to skip images for faster processing
IMAGE_TIMEOUT = 5  # Reduced timeout for image downloads (seconds)

# Load CLIP model with fast processor
print("Loading CLIP model...")
if torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print("🔥 Using device:", device)
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
model.eval()  # Set to evaluation mode

# Initialize both with use_fast=True
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)
tokenizer = processor.tokenizer  # Get the tokenizer from processor

def download_image(url, product_id, retries=1):  # Reduced retries from 3 to 1
    """Download and save an image with retries"""
    for attempt in range(retries):
        try:
            response = requests.get(url, stream=True, timeout=IMAGE_TIMEOUT)
            if response.status_code == 200:
                img = Image.open(BytesIO(response.content)).convert('RGB')
                img_path = f"dataset/images/{product_id}.jpg"
                img.save(img_path)
                return img_path
        except Exception as e:
            print(f"Attempt {attempt + 1} failed for {url}: {str(e)}")
            time.sleep(2)
    return None

def process_image_urls(image_urls, product_id):
    """Process multiple image URLs for a product"""
    if pd.isna(image_urls) or not isinstance(image_urls, str):
        return None
    
    # Clean URLs and take first valid one
    urls = [url.strip() for url in image_urls.split('|') if url.strip()]
    for url in urls:
        if any(url.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.webp']):
            # Fix common URL issues
            if url.startswith('https:/') and not url.startswith('https://'):
                url = url.replace('https:/', 'https://')
            elif url.startswith('http:/') and not url.startswith('http://'):
                url = url.replace('http:/', 'http://')
                
            img_path = download_image(url, product_id)
            if img_path:
                return img_path
    return None

def safe_str(value, default=""):
    """Safely convert value to string, handling NaN and None"""
    if pd.isna(value) or value is None:
        return default
    return str(value)

def generate_embeddings(row):
    """Generate embeddings for a product with all images"""
    # Safely extract product ID
    product_id = safe_str(row.get('Uniq Id', ''), 'unknown')
    if not product_id or product_id == 'unknown':
        raise ValueError("Missing product ID")
    
    # Safely extract all fields with defaults
    product_name = safe_str(row.get('Product Name', ''), 'Unknown Product')
    category = safe_str(row.get('Category', ''), 'Uncategorized')
    price = safe_str(row.get('Selling Price', ''), 'N/A')
    about = safe_str(row.get('About Product', ''), '')
    specs = safe_str(row.get('Product Specification', ''), '')
    
    # Enhanced text with metadata
    enhanced_text = (
        f"Product: {product_name}. "
        f"Category: {category}. "
        f"Price: {price}. "
        f"Description: {about}. "
        f"Specs: {specs}"
    )
    
    # Text embedding - Use CLIP model projection (512-dim)
    text_inputs = processor(text=enhanced_text, return_tensors="pt", padding=True, truncation=True, max_length=77)
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    with torch.no_grad():
        # get_text_features returns the projected 512-dim embedding
        text_outputs = model.get_text_features(**text_inputs)
        
        # Handle different return types
        if isinstance(text_outputs, torch.Tensor):
            text_embedding = text_outputs
        elif hasattr(text_outputs, 'text_embeds'):
            text_embedding = text_outputs.text_embeds
        elif hasattr(text_outputs, 'pooler_output'):
            text_embedding = text_outputs.pooler_output
        else:
            # Fallback for tuple or other structure
            text_embedding = text_outputs[0] if isinstance(text_outputs, (tuple, list)) else text_outputs
            
        text_embedding = text_embedding.detach().cpu().numpy().flatten()
    
    # Process ALL images (only if SKIP_IMAGES is False)
    image_embeddings = []
    image_paths = []
    
    if not SKIP_IMAGES:  # Only process images if not skipping
        image_url = row.get('Image', None)
        if image_url and not pd.isna(image_url):
            urls = [url.strip() for url in str(image_url).split('|') if url.strip()]
            
            # Only process first image for speed (keep this optimization)
            for i, url in enumerate(urls[:1]):  
                # Skip placeholder images
                if any(placeholder in url.lower() 
                       for placeholder in ['transparent-pixel', 'placeholder', 'no-image']):
                    continue
                    
                img_path = f"dataset/images/{product_id}_{i}.jpg"
                
                # Download image if not already exists
                if not os.path.exists(img_path):
                    try:
                        response = requests.get(url, timeout=IMAGE_TIMEOUT)
                        if response.status_code == 200:
                            Image.open(BytesIO(response.content)).convert('RGB').save(img_path)
                    except Exception as e:
                        # Silently skip failed downloads
                        continue
                
                # Generate embedding for each valid image
                if os.path.exists(img_path):
                    try:
                        image = Image.open(img_path)
                        image_inputs = processor(images=image, return_tensors="pt")
                        image_inputs = {k: v.to(device) for k, v in image_inputs.items()}
                        with torch.no_grad():
                            # get_image_features returns the projected 512-dim embedding
                            img_outputs = model.get_image_features(**image_inputs)
                            
                            # Handle different return types
                            if isinstance(img_outputs, torch.Tensor):
                                img_embedding = img_outputs
                            elif hasattr(img_outputs, 'image_embeds'):
                                img_embedding = img_outputs.image_embeds
                            elif hasattr(img_outputs, 'pooler_output'):
                                img_embedding = img_outputs.pooler_output
                            else:
                                img_embedding = img_outputs[0] if isinstance(img_outputs, (tuple, list)) else img_outputs
                            
                            img_embedding = img_embedding.detach().cpu().numpy().flatten()
                        
                        image_embeddings.append(img_embedding.tolist())
                        image_paths.append(img_path)
                    except Exception as e:
                        # Silently skip failed image processing
                        pass
    
    return {
        "product_id": product_id,
        "text_embedding": text_embedding.tolist(),
        "image_embeddings": image_embeddings,  # List of all image embeddings
        "image_paths": image_paths,  # List of all image paths
        "metadata": {
            "name": product_name,
            "category": category,
            "price": price
        }
    }

# Generate embeddings for all products
print("\n" + "="*60)
print("GENERATING EMBEDDINGS")
print("="*60)
print(f"Dataset size: {len(df)} products")
print(f"Skip images: {SKIP_IMAGES}")
print(f"Device: {device}")
if SKIP_IMAGES:
    print("⚡ FAST MODE: Only generating text embeddings (no images)")
    print(f"   Estimated time: ~{len(df)*2//60} minutes")
else:
    print(f"   Processing images with {IMAGE_TIMEOUT}s timeout")
    print(f"   Estimated time: ~{len(df)*10//60} minutes")
print("="*60 + "\n")

embeddings = []
failed_products = []

for _, row in tqdm(df.iterrows(), total=len(df)):
    try:
        embedding = generate_embeddings(row)
        embeddings.append(embedding)
    except Exception as e:
        print(f"Failed to process product {row['Uniq Id']}: {str(e)}")
        failed_products.append(row['Uniq Id'])

# Save results
with open("embeddings/all_embeddings.json", "w") as f:
    json.dump(embeddings, f, indent=2)

print(f"\nCompleted! Successfully processed {len(embeddings)} products")
print(f"Failed to process {len(failed_products)} products")
if failed_products:
    print("Failed product IDs:", failed_products)