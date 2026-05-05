import cv2
import numpy as np
import uvicorn
import os
import io
import asyncio
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Form
from fastapi.responses import Response, JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from iopaint.model_manager import ModelManager
from iopaint.schema import InpaintRequest
import torch
from transformers import (
    Qwen2_5_VL_ForConditionalGeneration,
    AutoProcessor,
    pipeline,
)
from qwen_vl_utils import process_vision_info
from PIL import Image

api_key = os.environ.get("api_key")

app = FastAPI(title="IOPaint Service")

# Locks to prevent race conditions during model loading
lama_lock = asyncio.Lock()
vlm_lock = asyncio.Lock()
nsfw_lock = asyncio.Lock()

# Global variables
VERSION = "1.1.5 (Optimized & Thread-Safe)"
model_manager = None
lama_model = None
vlm_model = None
vlm_processor = None
nsfw_classifier = None


async def get_model():
    """Lazy load Inpaint model with lock"""
    global model_manager, lama_model
    async with lama_lock:
        if model_manager is None:
            print(f"Loading IOPaint ModelManager (Version: {VERSION})...")
            device = "cuda" if os.environ.get("USE_GPU") == "true" else "cpu"
            model_manager = ModelManager(name="lama", device=device)
            lama_model = model_manager
    return lama_model


async def get_nsfw_model():
    """Lazy load NSFW detection model with lock"""
    global nsfw_classifier
    async with nsfw_lock:
        if nsfw_classifier is None:
            print("Loading NSFW detection model (viddexa/nsfw-detection-2-mini)...")
            device = 0 if os.environ.get("USE_GPU") == "true" else -1
            nsfw_classifier = pipeline(
                "image-classification",
                model="viddexa/nsfw-detection-2-mini",
                device=device,
            )
    return nsfw_classifier


async def get_vlm():
    """Lazy load Qwen2.5-VL-7B-Instruct model with lock"""
    global vlm_model, vlm_processor
    async with vlm_lock:
        if vlm_model is None:
            print(f"Loading Qwen2.5-VL-7B-Instruct...")
            try:
                use_gpu = os.environ.get("USE_GPU") == "true"
                device_map = "cuda" if use_gpu else "cpu"
                model_id = "Qwen/Qwen2.5-VL-7B-Instruct"

                print(f"Loading model {model_id} to {device_map}...")

                vlm_processor = AutoProcessor.from_pretrained(
                    model_id, trust_remote_code=True
                )

                torch_dtype = torch.float16 if use_gpu else torch.float32
                quantization_config = None
                if use_gpu:
                    from transformers import BitsAndBytesConfig

                    quantization_config = BitsAndBytesConfig(load_in_4bit=True)

                vlm_model = Qwen2_5_VL_ForConditionalGeneration.from_pretrained(
                    model_id,
                    torch_dtype=torch_dtype,
                    device_map="auto" if use_gpu else None,
                    quantization_config=quantization_config,
                    attn_implementation="flash_attention_2" if use_gpu else "eager",
                    trust_remote_code=True,
                )
                vlm_model.eval()
                print("Qwen2.5-VL-7B-Instruct loaded successfully.")
            except Exception as e:
                print(f"Failed to load VLM model: {e}")
                raise e
    return vlm_model, vlm_processor


@app.on_event("startup")
async def startup_event():
    await get_model()


@app.get("/")
def read_root():
    return {"status": "IOPaint Service Running", "model": "LaMa", "version": VERSION}


@app.post("/inpaint")
async def inpaint(image: UploadFile = File(...), mask: UploadFile = File(...)):
    """
    Upload an image and a mask.
    The mask should be a grayscale image where white (255) pixels indicate the area to inpaint.
    """
    try:
        # Read image content
        image_content = await image.read()
        image_nparr = np.frombuffer(image_content, np.uint8)
        img = cv2.imdecode(image_nparr, cv2.IMREAD_COLOR)

        # Read mask content
        mask_content = await mask.read()
        mask_nparr = np.frombuffer(mask_content, np.uint8)
        # Read as grayscale
        msk = cv2.imdecode(mask_nparr, cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        if msk is None:
            raise HTTPException(status_code=400, detail="Invalid mask file")

        # Ensure mask shape matches image shape
        h, w = img.shape[:2]
        mh, mw = msk.shape[:2]

        if (h, w) != (mh, mw):
            print(f"Resizing mask from {(mh, mw)} to {(h, w)}")
            msk = cv2.resize(msk, (w, h), interpolation=cv2.INTER_NEAREST)

        # Inpaint
        print("Inpainting...")
        inpaint_model = await get_model()

        # IOPaint expects RGB image
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Perform inpainting
        res_img_rgb = inpaint_model(img_rgb, msk, InpaintRequest())

        # Return Result
        _, encoded_img = cv2.imencode(".jpg", res_img_rgb)

        # Optional Cleanup
        if os.environ.get("USE_GPU") == "true":
            torch.cuda.empty_cache()

        return Response(content=encoded_img.tobytes(), media_type="image/jpeg")

    except Exception as e:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/vlm")
async def vlm_chat(image: UploadFile = File(...), text: str = Form(...)):
    """
    Qwen2.5-VL Interface
    """
    try:
        # Read image
        image_content = await image.read()
        pil_image = Image.open(io.BytesIO(image_content)).convert("RGB")

        # Load model
        model, processor = await get_vlm()

        # Prepare messages
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": text},
                ],
            }
        ]

        # Preparation for inference
        text_input = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        # Move inputs to device
        inputs = inputs.to(model.device)

        # Inference
        print("Running VLM inference...")
        generated_ids = model.generate(**inputs, max_new_tokens=512)

        # Decode output
        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        # Cleanup GPU cache
        if os.environ.get("USE_GPU") == "true":
            torch.cuda.empty_cache()

        return JSONResponse(content={"response": output_text})

    except Exception as e:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/nsfw")
async def nsfw_check(image: UploadFile = File(...)):
    """
    NSFW Detection Interface
    """
    try:
        # Read image
        image_content = await image.read()
        pil_image = Image.open(io.BytesIO(image_content)).convert("RGB")

        # Load model
        classifier = await get_nsfw_model()

        # Inference
        results = classifier(pil_image)

        # Convert to dictionary
        scores = {result["label"]: result["score"] for result in results}

        # Cleanup GPU cache
        if os.environ.get("USE_GPU") == "true":
            torch.cuda.empty_cache()

        return JSONResponse(content={"scores": scores})

    except Exception as e:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
